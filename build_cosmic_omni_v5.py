"""
build_cosmic_omni_v5.py - Cosmic v0.7 `cosmic_omni_v5` corpus: verified compositional Three.js + v4 replay.
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

What changes vs v4:
  * v4's 20,000 Three.js examples came from 12 fixed templates, so the model memorized templates
    instead of reading the prompt (e.g. writing a pendulum for a cube prompt).
  * v5 replaces ALL of them with examples built from an explicit spec (tools/threejs_synth.py):
    13 shapes x 10 materials x 36 colors x 5 layouts x 9 animations x lighting/shadows/controls/
    resize/fog/background, compound objects, particles, InstancedMesh, raycast picking, keyboard
    movement, lighting rigs, "edit this code" tasks and debugging Q&A.
  * Every code example is EXECUTED against the real three.js library (tools/threejs_harness.mjs)
    and checked against its own spec (right geometry/color/material/count, lit, nothing sinks
    through the floor over 40 animation frames, animation actually moves, events registered,
    resize handler correct...). Anything that fails is dropped.
  * Every example is measured with the exact Cosmic BPE tokenizer and must fit the training window.
  * Replay mixing: all non-Three.js v4 examples (coding, math, logic, identity, v3 replay) are mixed
    back in so the model does not forget them.
  * Zero distillation: no external model produced any of this text.

Usage:
  python build_cosmic_omni_v5.py --v4-train cosmic_omni_v4_train.txt --v4-val cosmic_omni_v4_val.txt \
      --tok cosmic_bpe_6144.cbpe --three-root <node_modules/three> --out-dir <dir>
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tools"))
import threejs_synth as T  # noqa: E402
from cosmic_bpe import CosmicBPE  # noqa: E402

THREE_RE = re.compile(r"three\.?js|THREE\.", re.I)


def split_examples(text):
    out = []
    for raw in text.replace("\r\n", "\n").split("\n\nUser: "):
        raw = raw.strip()
        if not raw:
            continue
        if not raw.startswith("User: "):
            raw = "User: " + raw
        if "\nAssistant: " in raw:
            out.append(raw)
    return out


def prompt_of(text):
    return text[: text.find("\nAssistant: ")]


def verify(cands, three_root, work, tag):
    """Run every code example through the harness; return set of passing indices."""
    inp = os.path.join(work, f"v5_{tag}_in.jsonl")
    outp = os.path.join(work, f"v5_{tag}_out.jsonl")
    with open(inp, "w", encoding="utf-8") as f:
        for i, ex in enumerate(cands):
            if ex["code"]:
                f.write(json.dumps(dict(id=i, kind=ex["kind"], code=ex["code"], fn=ex["fn"], checks=ex["checks"])) + "\n")
    env = dict(os.environ, THREE_ROOT=three_root)
    r = subprocess.run(["node", os.path.join(HERE, "tools", "threejs_harness.mjs"), inp, outp],
                       env=env, capture_output=True, text=True)
    print("   ", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-400:], flush=True)
    ok, fails = set(), {}
    with open(outp, encoding="utf-8") as f:
        for line in f:
            res = json.loads(line)
            if res["ok"]:
                ok.add(int(res["id"]))
            else:
                for e in res["errors"]:
                    k = e[:70]
                    fails[k] = fails.get(k, 0) + 1
    for i, ex in enumerate(cands):
        if not ex["code"]:
            ok.add(i)  # text-only debugging answers (not executable)
    return ok, fails


def make_three(n_target, seed, tok, max_tokens, three_root, work, tag, banned_prompts=frozenset()):
    rng = random.Random(seed)
    kept, seen = [], set(banned_prompts)
    stats = dict(generated=0, dup=0, too_long=0, harness_fail=0, kinds={})
    fail_reasons = {}
    while len(kept) < n_target:
        batch = []
        while len(batch) < 4000:
            ex, kind = T.generate(rng)
            stats["generated"] += 1
            p = prompt_of(ex["text"])
            if p in seen:
                stats["dup"] += 1
                continue
            pl, al = tok.sft_lengths(ex["text"])
            if pl + al > max_tokens:
                stats["too_long"] += 1
                continue
            seen.add(p)
            ex["gen"] = kind
            batch.append(ex)
        ok, fails = verify(batch, three_root, work, tag)
        for k, v in fails.items():
            fail_reasons[k] = fail_reasons.get(k, 0) + v
        for i, ex in enumerate(batch):
            if i in ok:
                kept.append(ex)
                stats["kinds"][ex["gen"]] = stats["kinds"].get(ex["gen"], 0) + 1
            else:
                stats["harness_fail"] += 1
        print(f"  [{tag}] kept {len(kept):,}/{n_target:,} (generated {stats['generated']:,})", flush=True)
    kept = kept[:n_target]
    stats["top_fail_reasons"] = sorted(fail_reasons.items(), key=lambda x: -x[1])[:10]
    return kept, stats, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-train", required=True)
    ap.add_argument("--v4-val", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--three-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--three-train", type=int, default=48000)
    ap.add_argument("--three-val", type=int, default=1500)
    ap.add_argument("--three-frac", type=float, default=0.62, help="share of Three.js examples in train")
    ap.add_argument("--max-tokens", type=int, default=1024, help="prompt+answer tokens (= --seq used for training)")
    ap.add_argument("--seed", type=int, default=2026_12_04)
    a = ap.parse_args()
    t0 = time.time()
    tok = CosmicBPE(a.tok)
    work = os.path.join(a.out_dir, "v5_work")
    os.makedirs(work, exist_ok=True)

    print("== Three.js train (generate -> token filter -> execute & check against spec)")
    tr3, st_tr, seen = make_three(a.three_train, a.seed, tok, a.max_tokens, a.three_root, work, "train")
    print("== Three.js val (disjoint prompts)")
    va3, st_va, _ = make_three(a.three_val, a.seed + 1, tok, a.max_tokens, a.three_root, work, "val", banned_prompts=seen)

    print("== Replay from v4 (everything except the old template Three.js examples)")
    v4_tr = split_examples(open(a.v4_train, encoding="utf-8").read())
    v4_va = split_examples(open(a.v4_val, encoding="utf-8").read())
    rep_tr = [e for e in v4_tr if not THREE_RE.search(e)]
    rep_va = [e for e in v4_va if not THREE_RE.search(e)]
    fit = lambda e: sum(tok.sft_lengths(e)) <= a.max_tokens  # noqa: E731
    rep_tr = [e for e in rep_tr if fit(e)]
    rep_va = [e for e in rep_va if fit(e)]
    rng = random.Random(a.seed + 2)
    n_rep = int(len(tr3) * (1 - a.three_frac) / a.three_frac)
    rng.shuffle(rep_tr)
    rep_tr = rep_tr[: min(n_rep, len(rep_tr))]
    rng.shuffle(rep_va)
    rep_va = rep_va[: a.three_val]

    train = [e["text"] for e in tr3] + rep_tr
    val = [e["text"] for e in va3] + rep_va
    rng.shuffle(train)
    rng.shuffle(val)
    tr_path = os.path.join(a.out_dir, "cosmic_omni_v5_train.txt")
    va_path = os.path.join(a.out_dir, "cosmic_omni_v5_val.txt")
    open(tr_path, "w", encoding="utf-8", newline="\n").write("\n\n".join(train) + "\n")
    open(va_path, "w", encoding="utf-8", newline="\n").write("\n\n".join(val) + "\n")

    def toks(lst):
        return sum(sum(tok.sft_lengths(e)) for e in lst)

    summary = dict(
        train_examples=len(train), val_examples=len(val), three_train=len(tr3), replay_train=len(rep_tr),
        three_val=len(va3), replay_val=len(rep_va), three_frac=round(len(tr3) / len(train), 4),
        train_tokens=toks(train), val_tokens=toks(val),
        train_mb=round(os.path.getsize(tr_path) / 1e6, 2), val_mb=round(os.path.getsize(va_path) / 1e6, 2),
        three_stats_train=st_tr, three_stats_val=st_va, max_tokens=a.max_tokens, seconds=round(time.time() - t0, 1),
    )
    json.dump(summary, open(os.path.join(a.out_dir, "cosmic_omni_v5_stats.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("three_stats")}, indent=2))


if __name__ == "__main__":
    main()
