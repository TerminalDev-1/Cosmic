"""
build_csm2a_v6.py - corpus `csm2a_v6` for CSM2A-1.5B run 6 (30 min, resumed from CSM2A-1.5B-2026-12-05-2224).
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Talmeez's brief: more prompts passed (goal 10/10 code and 10/10 passes on the fast benchmark), shaded and more
creative Three.js instead of flat scenes. Run 5 passed 2/10: rare kinds still grabbed the wrong template, HTML pages
named the asked colour in <think> but wrote another in the code, and the scenes looked plain. So (tools/gen_csm2a_v6.py,
threejs_synth.STYLE = "shaded"):
  * Three.js, ~59% of tokens, all with attribute markers for `--attr-weight`:
      - new harness-verified examples (rare kinds oversampled, many phrasings), shaded look (tuned highlights, rim light; no outlines since run 6),
      - kind-contrast groups: the same sentence frame filled with 3 different kinds of object,
      - module + HTML page format pairs, animation-heavy minimal pairs, requirement drills.
  * Replay, ~41%: Python, English, csm2a_v5 Three.js (with its markers) and csm2a_v1 general examples.
Every example fits 2,048 tokens and ends with <|eot|>; no new prompt was seen in csm2a_v1-v5, the benchmarks or the QA
prompt sets; no val prompt is in train. Val is written without markers. Zero distillation.

  python build_csm2a_v6.py --data <smol_exp/data> --tok cosmic_bpe_6144.cbpe --gen-dir <dir> --bench-dir bench \
      --qa-prompts csm2a_live_prompts.txt csm2a_v2_qa_prompts.txt bench_threejs_v1_fast_prompts.txt --out-dir <dir>
"""
import argparse
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tools"))
from attr_marks import ATTR_CLOSE, ATTR_OPEN, mark  # noqa: E402
from build_csm2a_v1 import (EOT, OLD_IDENTITY_RE, STALE_ID_RE, THREE_RE, passages, prompt_of, split_examples,  # noqa: E402
                            stories, take_tokens)
from cosmic_bpe import CosmicBPE  # noqa: E402

PY_RE = re.compile(r"```python|\bdef \w+\(|\bimport \w+")
GENERIC = ("User: Tell me a short story", "User: Write a short story", "User: Can you tell me a bedtime",
           "User: Write a short story about", "User: Tell me a story about", "User: Can you write a bedtime",
           "User: Write a children's story", "User: Continue this passage", "User: Keep writing from here",
           "User: Write the rest of this paragraph", "User: Finish this text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--qa-prompts", nargs="*", default=[])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--tok-threejs", type=float, default=2.8e6)
    ap.add_argument("--tok-contrast", type=float, default=1.4e6)
    ap.add_argument("--tok-format", type=float, default=1.6e6)
    ap.add_argument("--tok-pairs", type=float, default=1.2e6)
    ap.add_argument("--tok-drills", type=float, default=0.3e6)
    ap.add_argument("--tok-python", type=float, default=1.7e6)
    ap.add_argument("--tok-english", type=float, default=1.3e6)
    ap.add_argument("--tok-replay-v5", type=float, default=1.2e6)
    ap.add_argument("--tok-replay-v1", type=float, default=0.9e6)
    ap.add_argument("--seed", type=int, default=2026_12_05_14)
    ap.add_argument("--name", default="csm2a_v6", help="corpus name / gen-file prefix (csm2a_v7a ... for the 2-hour run sets)")
    a = ap.parse_args()
    t0 = time.time()
    rng = random.Random(a.seed)
    tok = CosmicBPE(a.tok)
    cache = {}

    def toklen(e):
        n = cache.get(e)
        if n is None:
            n = cache[e] = sum(tok.sft_lengths(e))
        return n

    fit = lambda e: toklen(e) <= a.max_tokens and e.rstrip().endswith(EOT)  # noqa: E731
    D = lambda f: os.path.join(a.data, f)  # noqa: E731
    rd = lambda f: split_examples(open(D(f), encoding="utf-8").read())  # noqa: E731

    v1_tr, v2_tr, v3_tr = rd("csm2a_v1_train.txt"), rd("csm2a_v2_train.txt"), rd("csm2a_v3_train.txt")
    v4_tr, v5_tr = rd("csm2a_v4_train.txt"), rd("csm2a_v5_train.txt")  # carry attribute markers; prompts never marked
    unmark = lambda e: e.replace(ATTR_OPEN, "").replace(ATTR_CLOSE, "")  # noqa: E731
    old_prompts = {prompt_of(e) for e in v1_tr + v2_tr + v3_tr + v4_tr + v5_tr}
    for f in ("csm2a_v1_val.txt", "csm2a_v2_val.txt", "csm2a_v3_val.txt", "csm2a_v4_val.txt", "csm2a_v5_val.txt"):
        old_prompts |= {prompt_of(e) for e in rd(f)}
    held = set()  # benchmark + QA prompts: never in train, new or replay
    for b in ("threejs_v1", "threejs_flair_v1"):
        p = os.path.join(a.bench_dir, b, "specs.jsonl")
        if os.path.exists(p):
            held |= {json.loads(l)["prompt"].split("\nAssistant: ")[0] for l in open(p, encoding="utf-8")}
    for f in a.qa_prompts:
        held |= {q.split("\nAssistant:")[0].strip("\r\n") for q in open(f, encoding="utf-8").read().split("<<<COSMIC_PROMPT>>>")
                 if q.strip()}

    def load_gen(name):
        rows = [json.loads(l) for l in open(os.path.join(a.gen_dir, name), encoding="utf-8")]
        return [r for r in rows if prompt_of(r["text"]) not in old_prompts and prompt_of(r["text"]) not in held
                and fit(r["text"])]

    def load_groups(name, k):  # consecutive groups of k (format pairs: module + page; minimal pairs: 3)
        rows = [json.loads(l) for l in open(os.path.join(a.gen_dir, name), encoding="utf-8")]
        groups = [rows[i:i + k] for i in range(0, len(rows) - k + 1, k)]
        return [g for g in groups if all(prompt_of(r["text"]) not in old_prompts and prompt_of(r["text"]) not in held
                                         and fit(r["text"]) for r in g)]

    three, drills = load_gen(a.name + "_threejs.jsonl"), load_gen(a.name + "_drills.jsonl")
    fmt_groups, pair_groups = load_groups(a.name + "_format.jsonl", 2), load_groups(a.name + "_pairs.jsonl", 3)
    con_groups = load_groups(a.name + "_contrast.jsonl", 3)
    print(f"[gen] three {len(three)} contrast groups {len(con_groups)} format pairs {len(fmt_groups)} "
          f"pair groups {len(pair_groups)} drills {len(drills)} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # Python replay: old Cosmic corpora + csm2a_v2 Python, one example per prompt, QA / bench prompts excluded
    py, seen_p = [], set()
    for f in ("csm2a_v2_train.txt", "cosmic_omni_v3_train.txt", "cosmic_omni_v2_train.txt", "cosmic_omni_train.txt",
              "cosmic_omni_v4_train.txt"):
        if not os.path.exists(D(f)):
            continue
        for e in rd(f):
            if not e.rstrip().endswith(EOT):
                e = e.rstrip() + "\n" + EOT
            p = prompt_of(e)
            if (PY_RE.search(e) and not THREE_RE.search(e) and not OLD_IDENTITY_RE.search(e) and p not in held
                    and p not in seen_p and fit(e)):
                seen_p.add(p)
                py.append(e)
    v1_set = set(v1_tr)
    st = [e for e in stories(D("tinystories_train_120m.txt"), random.Random(a.seed + 1), a.tok_english * 0.6 * 6.5)
          if fit(e) and e not in v1_set and prompt_of(e) not in held]
    ps = [e for e in passages(D("fineweb_edu_train_120m.txt"), random.Random(a.seed + 2), a.tok_english * 0.4 * 6.5)
          if fit(e) and e not in v1_set and prompt_of(e) not in held]
    rep5_pool = [e for e in v5_tr if THREE_RE.search(e) and fit(unmark(e)) and prompt_of(e) not in held]
    rep1_pool = [e for e in v1_tr if not THREE_RE.search(e) and fit(e) and prompt_of(e) not in held]
    print(f"[replay pools] python {len(py)} stories {len(st)} passages {len(ps)} v5-three {len(rep5_pool)} "
          f"v1-general {len(rep1_pool)} ({time.time() - t0:.0f}s)", flush=True)

    def split_val(pool, n):
        pool = list(pool)
        rng.shuffle(pool)
        return pool[n:], pool[:n]

    three, three_va = split_val(three, 200)
    fmt_groups, fg_va = split_val(fmt_groups, 100)
    con_groups, cg_va = split_val(con_groups, 60)
    pair_groups, pg_va = split_val(pair_groups, 50)
    drills, drills_va = split_val(drills, 100)
    py, py_va = split_val(py, 150)
    st, st_va = split_val(st, 75)
    ps, ps_va = split_val(ps, 75)

    take_rows = lambda rows, budget: take_tokens(rows, budget, lambda r: toklen(r["text"]), rng)  # noqa: E731
    three_t, t_three = take_rows(three, a.tok_threejs)
    fg_t, t_fmt = take_tokens(fmt_groups, a.tok_format, lambda g: sum(toklen(r["text"]) for r in g), rng)
    cg_t, t_con = take_tokens(con_groups, a.tok_contrast, lambda g: sum(toklen(r["text"]) for r in g), rng)
    pg_t, t_pairs = take_tokens(pair_groups, a.tok_pairs, lambda g: sum(toklen(r["text"]) for r in g), rng)
    drills_t, t_drills = take_rows(drills, a.tok_drills)
    py_t, t_py = take_tokens(py, a.tok_python, toklen, rng)
    st_t, t_st = take_tokens(st, a.tok_english * 0.6, toklen, rng)
    ps_t, t_ps = take_tokens(ps, a.tok_english * 0.4, toklen, rng)
    r5_t, t_r5 = take_tokens(rep5_pool, a.tok_replay_v5, lambda e: toklen(unmark(e)), rng)
    r1_t, t_r1 = take_tokens(rep1_pool, a.tok_replay_v1, toklen, rng)

    # groups stay together in the shuffled file, so a module and its page (or the 3 minimal pairs) are seen close by
    units = [[mark(r["text"], r["checks"])] for r in three_t + drills_t]
    units += [[mark(r["text"], r["checks"]) for r in g] for g in fg_t + pg_t + cg_t]
    marked = [e for u in units for e in u]
    units += [[e] for e in py_t + st_t + ps_t + r5_t + r1_t]
    rng.shuffle(units)
    train = [e for u in units for e in u]
    val = ([r["text"] for r in three_va + [r for g in fg_va + cg_va + pg_va for r in g] + drills_va]
           + py_va + st_va + ps_va)
    tr_p = {prompt_of(unmark(e)) for e in train}
    leak = [e for e in val if prompt_of(e) in tr_p and not prompt_of(e).startswith(GENERIC)]
    val = [e for e in val if e not in leak]
    rng.shuffle(val)
    os.makedirs(a.out_dir, exist_ok=True)
    trp, vap = os.path.join(a.out_dir, a.name + "_train.txt"), os.path.join(a.out_dir, a.name + "_val.txt")
    open(trp, "w", encoding="utf-8", newline="\n").write("\n\n".join(train) + "\n")
    open(vap, "w", encoding="utf-8", newline="\n").write("\n\n".join(val) + "\n")
    toks = dict(threejs=t_three, contrast=t_con, format_pairs=t_fmt, pairs=t_pairs, drills=t_drills, python=t_py,
                stories=t_st, passages=t_ps, replay_v5_three=t_r5, replay_v1_general=t_r1)
    tot = sum(toks.values())
    three_tot = t_three + t_con + t_fmt + t_pairs + t_drills
    summary = dict(
        train_examples=len(train), val_examples=len(val), train_tokens=tot, tokens=toks,
        share=dict(threejs_new=round(three_tot / tot, 3), replay=round(1 - three_tot / tot, 3),
                   **{k: round(v / tot, 3) for k, v in toks.items()}),
        examples=dict(threejs=len(three_t), contrast=3 * len(cg_t), format=2 * len(fg_t), pairs=3 * len(pg_t),
                      drills=len(drills_t), python=len(py_t), stories=len(st_t), passages=len(ps_t), replay_v5=len(r5_t),
                      replay_v1=len(r1_t)),
        threejs_kinds={k: sum(1 for r in three_t if r["kind"] == k) for k in sorted({r["kind"] for r in three_t})},
        marked_examples=sum(1 for e in marked if ATTR_OPEN in e), marked_spans=sum(e.count(ATTR_OPEN) for e in marked),
        max_example_tokens=max(toklen(unmark(e)) for e in train),
        val_leaks_dropped=len(leak), held_prompts_in_train=sum(1 for p in tr_p if p in held),
        new_prompts_seen_before=sum(1 for e in marked if prompt_of(e) in old_prompts),
        old_identity_lines_in_train=sum(1 for e in train if STALE_ID_RE.search(e)),
        examples_without_eot=sum(1 for e in train if not unmark(e).rstrip().endswith(EOT)),
        markers_in_val=sum(1 for e in val if ATTR_OPEN in e),
        train_mb=round(os.path.getsize(trp) / 1e6, 2), val_mb=round(os.path.getsize(vap) / 1e6, 2),
        seconds=round(time.time() - t0, 1),
    )
    json.dump(summary, open(os.path.join(a.out_dir, a.name + "_stats.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
