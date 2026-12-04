"""
build_cosmic_omni_v6.py - Cosmic v0.7 Stage 8 corpus `cosmic_omni_v6`: prompt-binding drills + verified Three.js + replay.
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Why: the 200-min checkpoint learned the v5 answer format but ignores the prompt's content (0/10 on the
held-out benchmark: it plans a gold single mesh whatever was asked). v5 already pairs every prompt with
matching code, but a 25-min stage at 2 x 1024 tokens only sees ~730 examples. v6 fixes the signal:

  * Requirement drills (~27%): "What does this Three.js request ask for?" -> only the requirements
    checklist (shape -> geometry, count, color -> hex, material, layout, animation). Short, so many fit
    per minute, and every token of the answer depends on reading the prompt. Distinct prompt wording, so
    it never teaches the model to stop before writing code for a code request.
  * Minimal pairs (~22%): full helper-function examples in groups of 3 that use the SAME sentence and the
    same code randomness, with exactly one attribute swapped (shape, color, count, animation or material).
    The only way to get them all right is to read the attribute that changed. Each one is executed against
    real three.js and checked against its spec; failures are dropped.
  * Full v5 Three.js (~31%): harness-verified v5 examples that fit 768 tokens (keeps coding quality).
  * Replay (20%): non-Three.js v4 examples (Python/JS code, math, logic, identity) against forgetting.

All examples fit 768 tokens (train with --batch 3 --seq 768: 2,304 tokens per micro-batch vs 2 x 1024, 1.5x the
examples). Benchmark hold-outs (shape x animation pairs, benchmark phrasings) are never generated.
Zero distillation: no external model wrote any of it.

  python build_cosmic_omni_v6.py --v5-train v5/cosmic_omni_v5_train.txt --v5-val v5/cosmic_omni_v5_val.txt \
      --v4-train cosmic_omni_v4_train.txt --v4-val cosmic_omni_v4_val.txt --tok cosmic_bpe_6144.cbpe \
      --three-root <node_modules/three> --bench bench/threejs_v1 --out-dir <dir>
"""

import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tools"))
import threejs_synth as T  # noqa: E402
from cosmic_bpe import CosmicBPE  # noqa: E402
from build_cosmic_omni_v5 import THREE_RE, prompt_of, split_examples, verify  # noqa: E402

DRILL_FRAMES = [
    'What does this Three.js request ask for? List the requirements only, no code.\n"{req}"',
    'Read this Three.js request carefully and write down exactly what it needs (shape, count, color, material, layout, animation):\n"{req}"',
    'Extract the requirements from this request before coding it:\n"{req}"',
    'Checklist only, no code: what must a correct answer to this contain?\n"{req}"',
]
ATTRS = ["shape", "color", "count", "anim", "mat"]


def valid(g):
    """The same layout/animation rules make_group_spec enforces, plus the benchmark hold-out."""
    key, anim, lay = g["shape"]["key"], g["anim"], g["layout"]
    if (key, anim) in T.HOLDOUT_PAIRS:
        return False
    if anim == "wave" and lay != "grid":
        return False
    if anim == "orbit" and lay not in ("single", "circle"):
        return False
    if lay == "tower" and (anim not in ("none", "spin") or key not in ("cube", "box", "cylinder")):
        return False
    return True


def mutate(rng, g, attr):
    """Copy of spec g with exactly one attribute changed (None if no valid change exists)."""
    for _ in range(40):
        h = dict(g)
        if attr == "shape":
            key = rng.choice([k for k in T.SHAPE_KEYS if k != g["shape"]["key"]])
            h["shape"] = T.make_shape(rng, key, small=(g["layout"] in ("grid", "tower")))
        elif attr == "color":
            cn, cv = rng.choice([c for c in T.COLORS if c[0] != g["color"][0]])
            h["color"] = (cn, cv, True)
        elif attr == "count":
            lay = g["layout"]
            if lay == "single":
                return None
            if lay == "grid":
                h["rows"], h["cols"] = rng.choice([3, 4, 5]), rng.choice([3, 4, 5])
                h["n"] = h["rows"] * h["cols"]
            else:
                opts = {"row": [3, 4, 5, 6, 7, 8], "circle": [5, 6, 8, 10, 12],
                        "scatter": [6, 8, 10, 12, 15, 20], "tower": [3, 4, 5, 6]}[lay]
                h["n"] = rng.choice(opts)
            if h["n"] == g["n"]:
                continue
        elif attr == "anim":
            h["anim"] = rng.choice([a for a in T.ANIMS if a != g["anim"]])
            if h["anim"] not in ("none", "spin"):
                h["hover"] = False
        elif attr == "mat":
            h["mat"] = rng.choice([m for m in T.MATERIALS if m != g["mat"]])
        if valid(h):
            return h
    return None


def fn_example(g, seed):
    """gen_object_function for a given spec; `seed` fixes the wording and code randomness."""
    rng = random.Random(seed)
    c = T.group_code(rng, g)
    noun = g["shape"]["nouns"][0][1 if g["n"] > 1 else 0]
    fn = T.camel(rng.choice(T.FN_VERBS), g["color"][0] if g["color"][2] and rng.random() < 0.5 else "", noun)
    code = T.wrap_function(rng, fn, c["setup"], c["update"], c["ret"])
    obj = T.group_phrase(random.Random(seed + 1), g)
    prompt = random.Random(seed + 2).choice(T.FN_FRAMES).format(obj=obj)
    think = c["think"] + [f"Return {{ {c['ret']}{', update(t)' if c['update'] else ''} }} from {fn}(scene)."]
    checks = dict(meshes=c["checks_meshes"], floor=0, animated=c["animated"])
    return T.finish(prompt, think, code, "function", checks, fn=fn)


def drill(rng):
    g = T.make_group_spec(rng)
    c = T.group_code(random.Random(rng.random()), g)
    obj = T.group_phrase(rng, g)
    req = rng.choice(T.FN_FRAMES + T.MOD_FRAMES).format(obj=obj, extras="")
    prompt = rng.choice(DRILL_FRAMES).format(req=req)
    return f"User: {prompt}\nAssistant: " + "\n".join(c["think"]) + f"\n{T.EOT}"


def make_drills(n, seed, tok, max_tokens, seen):
    rng, out = random.Random(seed), []
    while len(out) < n:
        t = drill(rng)
        p = prompt_of(t)
        if p in seen or sum(tok.sft_lengths(t)) > max_tokens:
            continue
        seen.add(p)
        out.append(t)
    return out


def make_pairs(n, seed, tok, max_tokens, three_root, work, tag, seen):
    rng, kept, stats = random.Random(seed), [], dict(groups=0, dropped_groups=0, attrs={})
    while len(kept) < n:
        batch, groups = [], []
        while len(batch) < 3000:
            base = T.make_group_spec(rng)
            s = rng.randrange(1 << 30)
            if base["layout"] == "single":
                attrs = rng.sample([x for x in ATTRS if x != "count"], 2)
            elif rng.random() < 0.6:  # counts are where the benchmark misses most: oversample them
                attrs = ["count", rng.choice([x for x in ATTRS if x != "count"])]
            else:
                attrs = rng.sample(ATTRS, 2)
            specs = [base] + [mutate(rng, base, a) for a in attrs]
            if any(x is None for x in specs):
                continue
            exs = [fn_example(x, s) for x in specs]
            ps = [prompt_of(e["text"]) for e in exs]
            if len(set(ps)) < 3 or any(p in seen for p in ps):
                continue
            if any(sum(tok.sft_lengths(e["text"])) > max_tokens for e in exs):
                continue
            seen.update(ps)
            groups.append((len(batch), attrs))
            batch += exs
        ok, _ = verify(batch, three_root, work, tag)
        for start, attrs in groups:
            stats["groups"] += 1
            if all(i in ok for i in range(start, start + 3)):  # keep whole groups only
                kept += [batch[i]["text"] for i in range(start, start + 3)]
                for a in attrs:
                    stats["attrs"][a] = stats["attrs"].get(a, 0) + 1
            else:
                stats["dropped_groups"] += 1
        print(f"  [{tag}] minimal pairs kept {len(kept):,}/{n:,}", flush=True)
    return kept[: n - n % 3], stats


def main():
    ap = argparse.ArgumentParser()
    for k in ("v5-train", "v5-val", "v4-train", "v4-val", "tok", "three-root", "bench", "out-dir"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--drills", type=int, default=12000)
    ap.add_argument("--pairs", type=int, default=9999)
    ap.add_argument("--full", type=int, default=14000)
    ap.add_argument("--replay-frac", type=float, default=0.20)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--seed", type=int, default=2026_12_05)
    a = ap.parse_args()
    t0 = time.time()
    tok = CosmicBPE(a.tok)
    work = os.path.join(a.out_dir, "v6_work")
    os.makedirs(work, exist_ok=True)
    fit = lambda e: sum(tok.sft_lengths(e)) <= a.max_tokens  # noqa: E731

    bench_prompts = {json.loads(l)["prompt"].split("\nAssistant: ")[0] for l in open(os.path.join(a.bench, "specs.jsonl"), encoding="utf-8")}
    v5_tr = split_examples(open(a.v5_train, encoding="utf-8").read())
    v5_va = split_examples(open(a.v5_val, encoding="utf-8").read())
    seen = set(bench_prompts) | {prompt_of(e) for e in v5_va}  # never train on val or benchmark prompts

    print("== Requirement drills")
    dr_tr = make_drills(a.drills, a.seed, tok, a.max_tokens, seen)
    dr_va = make_drills(300, a.seed + 1, tok, a.max_tokens, seen)
    print("== Minimal pairs (executed + checked against their spec)")
    pr_tr, pst = make_pairs(a.pairs, a.seed + 2, tok, a.max_tokens, a.three_root, work, "train", seen)
    pr_va, _ = make_pairs(300, a.seed + 3, tok, a.max_tokens, a.three_root, work, "val", seen)

    print("== Full v5 Three.js (already harness-verified) + v4 replay, <= max tokens")
    rng = random.Random(a.seed + 4)
    full_tr = [e for e in v5_tr if THREE_RE.search(e) and fit(e) and prompt_of(e) not in bench_prompts]
    full_va = [e for e in v5_va if THREE_RE.search(e) and fit(e)]
    rng.shuffle(full_tr)
    rng.shuffle(full_va)
    full_tr, full_va = full_tr[: a.full], full_va[:500]
    rep_tr = [e for e in split_examples(open(a.v4_train, encoding="utf-8").read()) if not THREE_RE.search(e) and fit(e)]
    rep_va = [e for e in split_examples(open(a.v4_val, encoding="utf-8").read()) if not THREE_RE.search(e) and fit(e)]
    rng.shuffle(rep_tr)
    rng.shuffle(rep_va)
    new = len(dr_tr) + len(pr_tr) + len(full_tr)
    n_rep = round(new * a.replay_frac / (1 - a.replay_frac))
    rep_tr, rep_va = rep_tr[:n_rep], rep_va[:300]

    train = dr_tr + pr_tr + full_tr + rep_tr
    tr_p = {prompt_of(e) for e in train}
    rep_va = [e for e in rep_va if prompt_of(e) not in tr_p]  # v4 has a few prompts in both its train and val
    val = dr_va + pr_va + full_va + rep_va
    rng.shuffle(train)
    rng.shuffle(val)
    tr_path = os.path.join(a.out_dir, "cosmic_omni_v6_train.txt")
    va_path = os.path.join(a.out_dir, "cosmic_omni_v6_val.txt")
    open(tr_path, "w", encoding="utf-8", newline="\n").write("\n\n".join(train) + "\n")
    open(va_path, "w", encoding="utf-8", newline="\n").write("\n\n".join(val) + "\n")

    tr_prompts = {prompt_of(e) for e in train}
    summary = dict(
        train_examples=len(train), val_examples=len(val), drills=len(dr_tr), minimal_pairs=len(pr_tr),
        full_threejs=len(full_tr), replay=len(rep_tr), replay_frac=round(len(rep_tr) / len(train), 4),
        train_tokens=sum(sum(tok.sft_lengths(e)) for e in train),
        max_example_tokens=max(sum(tok.sft_lengths(e)) for e in train),
        bench_prompts_in_train=len(bench_prompts & tr_prompts),
        val_prompts_in_train=len({prompt_of(e) for e in val} & tr_prompts),
        pair_stats=pst, train_mb=round(os.path.getsize(tr_path) / 1e6, 2), seconds=round(time.time() - t0, 1),
    )
    json.dump(summary, open(os.path.join(a.out_dir, "cosmic_omni_v6_stats.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
