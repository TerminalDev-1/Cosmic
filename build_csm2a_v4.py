"""
build_csm2a_v4.py - corpus `csm2a_v4` for CSM2A-1.5B Stage 4 (40 min, resumed from Stage 3).
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Talmeez's Stage 4 brief: learn Three.js harder. Stage 3 (CSM2A-1.5B-2026-12-05-2014) writes complete HTML pages with
the right format, material and animation, but the wrong colour and count (2 orange cones -> 3 red; purple torus ->
rose), and its Python / English regressed after an 80% Three.js stage with 20% replay. So:
  * Three.js, ~55% of tokens, all with attribute markers (tools/attr_marks.py) for `--attr-weight`:
      - new harness-verified modules / functions (tools/gen_csm2a_v2_threejs.py --prefix csm2a_v4),
      - new complete HTML pages (same generator),
      - minimal pairs: 3 examples, same sentence, one attribute swapped, all executed (tools/gen_csm2a_v4_pairs.py),
      - requirement drills (checklist only).
  * Replay, ~45% (raised from 20%: Stage 3 forgot Python and English): Python tasks (old Cosmic corpora + csm2a_v2),
    English (fresh TinyStories / FineWeb-Edu), csm2a_v3 Three.js / HTML, and csm2a_v1 general examples (identity,
    chat, code).
Every example fits 2,048 tokens and ends with <|eot|>; no new prompt was seen in csm2a_v1-v3, the benchmarks or the QA
prompt sets; no val prompt is in train. Val is written without markers. Zero distillation.

  python build_csm2a_v4.py --data <smol_exp/data> --tok cosmic_bpe_6144.cbpe --gen-dir <dir> --bench-dir bench \
      --qa-prompts csm2a_live_prompts.txt csm2a_v2_qa_prompts.txt --out-dir <dir>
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
from attr_marks import ATTR_OPEN, mark  # noqa: E402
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
    ap.add_argument("--tok-threejs", type=float, default=3.2e6)
    ap.add_argument("--tok-html", type=float, default=2.6e6)
    ap.add_argument("--tok-pairs", type=float, default=2.4e6)
    ap.add_argument("--tok-drills", type=float, default=0.7e6)
    ap.add_argument("--tok-python", type=float, default=2.7e6)
    ap.add_argument("--tok-english", type=float, default=2.2e6)
    ap.add_argument("--tok-replay-v3", type=float, default=1.0e6)
    ap.add_argument("--tok-replay-v1", type=float, default=1.4e6)
    ap.add_argument("--seed", type=int, default=2026_12_05_9)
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
    old_prompts = {prompt_of(e) for e in v1_tr + v2_tr + v3_tr}
    for f in ("csm2a_v1_val.txt", "csm2a_v2_val.txt", "csm2a_v3_val.txt"):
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

    three, html = load_gen("csm2a_v4_threejs.jsonl"), load_gen("csm2a_v4_html.jsonl")
    pairs_raw, drills = load_gen("csm2a_v4_pairs.jsonl"), load_gen("csm2a_v4_drills.jsonl")
    # minimal pairs stay in whole groups of 3 (consecutive in the file, same sentence frame)
    pair_groups = [pairs_raw[i:i + 3] for i in range(0, len(pairs_raw) - 2, 3)]
    print(f"[gen] three {len(three)} html {len(html)} pair groups {len(pair_groups)} drills {len(drills)} "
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
    rep3_pool = [e for e in v3_tr if THREE_RE.search(e) and fit(e) and prompt_of(e) not in held]
    rep1_pool = [e for e in v1_tr if not THREE_RE.search(e) and fit(e) and prompt_of(e) not in held]
    print(f"[replay pools] python {len(py)} stories {len(st)} passages {len(ps)} v3-three {len(rep3_pool)} "
          f"v1-general {len(rep1_pool)} ({time.time() - t0:.0f}s)", flush=True)

    def split_val(pool, n):
        pool = list(pool)
        rng.shuffle(pool)
        return pool[n:], pool[:n]

    three, three_va = split_val(three, 200)
    html, html_va = split_val(html, 200)
    pair_groups, pg_va = split_val(pair_groups, 50)
    drills, drills_va = split_val(drills, 100)
    py, py_va = split_val(py, 150)
    st, st_va = split_val(st, 75)
    ps, ps_va = split_val(ps, 75)

    take_rows = lambda rows, budget: take_tokens(rows, budget, lambda r: toklen(r["text"]), rng)  # noqa: E731
    three_t, t_three = take_rows(three, a.tok_threejs)
    html_t, t_html = take_rows(html, a.tok_html)
    pg_t, t_pairs = take_tokens(pair_groups, a.tok_pairs, lambda g: sum(toklen(r["text"]) for r in g), rng)
    drills_t, t_drills = take_rows(drills, a.tok_drills)
    py_t, t_py = take_tokens(py, a.tok_python, toklen, rng)
    st_t, t_st = take_tokens(st, a.tok_english * 0.6, toklen, rng)
    ps_t, t_ps = take_tokens(ps, a.tok_english * 0.4, toklen, rng)
    r3_t, t_r3 = take_tokens(rep3_pool, a.tok_replay_v3, toklen, rng)
    r1_t, t_r1 = take_tokens(rep1_pool, a.tok_replay_v1, toklen, rng)

    marked = [mark(r["text"], r["checks"]) for r in three_t + html_t + [r for g in pg_t for r in g] + drills_t]
    train = marked + py_t + st_t + ps_t + r3_t + r1_t
    val = ([r["text"] for r in three_va + html_va + [r for g in pg_va for r in g] + drills_va]
           + py_va + st_va + ps_va)
    tr_p = {prompt_of(e.replace(ATTR_OPEN, "").replace("\x02", "")) for e in train}
    leak = [e for e in val if prompt_of(e) in tr_p and not prompt_of(e).startswith(GENERIC)]
    val = [e for e in val if e not in leak]
    rng.shuffle(train)
    rng.shuffle(val)
    os.makedirs(a.out_dir, exist_ok=True)
    trp, vap = os.path.join(a.out_dir, "csm2a_v4_train.txt"), os.path.join(a.out_dir, "csm2a_v4_val.txt")
    open(trp, "w", encoding="utf-8", newline="\n").write("\n\n".join(train) + "\n")
    open(vap, "w", encoding="utf-8", newline="\n").write("\n\n".join(val) + "\n")
    toks = dict(threejs=t_three, html=t_html, pairs=t_pairs, drills=t_drills, python=t_py, stories=t_st,
                passages=t_ps, replay_v3_three=t_r3, replay_v1_general=t_r1)
    tot = sum(toks.values())
    three_tot = t_three + t_html + t_pairs + t_drills
    summary = dict(
        train_examples=len(train), val_examples=len(val), train_tokens=tot, tokens=toks,
        share=dict(threejs_new=round(three_tot / tot, 3), replay=round(1 - three_tot / tot, 3),
                   **{k: round(v / tot, 3) for k, v in toks.items()}),
        examples=dict(threejs=len(three_t), html=len(html_t), pairs=3 * len(pg_t), drills=len(drills_t), python=len(py_t),
                      stories=len(st_t), passages=len(ps_t), replay_v3=len(r3_t), replay_v1=len(r1_t)),
        marked_examples=sum(1 for e in marked if ATTR_OPEN in e), marked_spans=sum(e.count(ATTR_OPEN) for e in marked),
        max_example_tokens=max(toklen(e.replace(ATTR_OPEN, "").replace("\x02", "")) for e in train),
        val_leaks_dropped=len(leak), held_prompts_in_train=sum(1 for p in tr_p if p in held),
        new_prompts_seen_before=sum(1 for e in marked if prompt_of(e) in old_prompts),
        old_identity_lines_in_train=sum(1 for e in train if STALE_ID_RE.search(e)),
        examples_without_eot=sum(1 for e in train if not e.rstrip().endswith(EOT)),
        markers_in_val=sum(1 for e in val if ATTR_OPEN in e),
        train_mb=round(os.path.getsize(trp) / 1e6, 2), val_mb=round(os.path.getsize(vap) / 1e6, 2),
        seconds=round(time.time() - t0, 1),
    )
    json.dump(summary, open(os.path.join(a.out_dir, "csm2a_v4_stats.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
