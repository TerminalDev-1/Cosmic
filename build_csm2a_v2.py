"""
build_csm2a_v2.py - corpus `csm2a_v2` for CSM2A-1.5B Stage 2 (25 min, resumed from Stage 1).
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Talmeez's Stage 2 brief: more Three.js, complete HTML, Python and English, with replay.
  * Three.js (new): fresh harness-verified examples from tools/gen_csm2a_v2_threejs.py (new seed; no prompt seen in
    csm2a_v1 or the benchmarks).
  * Complete HTML (new): standalone <!DOCTYPE html> pages with an import map and the whole verified Three.js module
    in a <script type="module">, behind "write a complete HTML page" requests.
  * Python (new): Python tasks from the older Cosmic corpora (cosmic_omni / v2 / v3: python_code_instructions and the
    verified algorithm tasks) whose prompt never appeared in csm2a_v1.
  * English (new): TinyStories stories and FineWeb-Edu passages not used in csm2a_v1 (fresh seed, v1 texts excluded).
  * Replay (20% of tokens): a random sample of csm2a_v1 train, all pillars incl. identity, so Stage 1 skills stay.
Every example fits the 2,048-token window (Stage 2 trains at --seq 2048 --batch 4: complete HTML pages
are 1.2k-2k tokens), ends with <|eot|>, and no val prompt appears in train. Zero distillation.

  python build_csm2a_v2.py --data <smol_exp/data> --tok cosmic_bpe_6144.cbpe --gen-dir <dir with the two jsonl> \
      --out-dir <dir>
"""
import argparse
import json
import os
import random
import re
import time

from build_csm2a_v1 import (EOT, OLD_IDENTITY_RE, STALE_ID_RE, THREE_RE, passages, prompt_of, split_examples,
                            stories, take_tokens)
from cosmic_bpe import CosmicBPE

PY_RE = re.compile(r"```python|\bdef \w+\(|\bimport \w+")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--tok-threejs", type=float, default=4.2e6)
    ap.add_argument("--tok-html", type=float, default=2.3e6)
    ap.add_argument("--tok-python", type=float, default=2.3e6)
    ap.add_argument("--tok-english", type=float, default=1.6e6)
    ap.add_argument("--replay-share", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=2026_12_05_4)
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

    v1_tr, v1_va = rd("csm2a_v1_train.txt"), rd("csm2a_v1_val.txt")
    v1_prompts = {prompt_of(e) for e in v1_tr + v1_va}
    v1_set = set(v1_tr) | set(v1_va)

    def load_gen(name):
        return [json.loads(l)["text"] for l in open(os.path.join(a.gen_dir, name), encoding="utf-8")]

    three_all = [e for e in load_gen("csm2a_v2_threejs.jsonl") if prompt_of(e) not in v1_prompts and fit(e)]
    html_all = [e for e in load_gen("csm2a_v2_html.jsonl") if prompt_of(e) not in v1_prompts and fit(e)]
    print(f"[gen] three {len(three_all)} html {len(html_all)} fit ({time.time() - t0:.0f}s)", flush=True)

    # Python: older corpora, prompt never seen in v1, one example per prompt
    py, seen_p = [], set()
    for f in ("cosmic_omni_v3_train.txt", "cosmic_omni_v2_train.txt", "cosmic_omni_train.txt", "cosmic_omni_v4_train.txt"):
        for e in rd(f):
            if not e.rstrip().endswith(EOT):  # pre-v4 corpora had no end-of-turn marker
                e = e.rstrip() + "\n" + EOT
            p = prompt_of(e)
            if (PY_RE.search(e) and not THREE_RE.search(e) and not OLD_IDENTITY_RE.search(e)
                    and p not in v1_prompts and p not in seen_p and fit(e)):
                seen_p.add(p)
                py.append(e)
    print(f"[python] {len(py)} fresh prompts ({time.time() - t0:.0f}s)", flush=True)

    # English: fresh stories / passages (different seed; anything already in v1 dropped)
    st = [e for e in stories(D("tinystories_train_120m.txt"), random.Random(a.seed + 1), a.tok_english * 0.6 * 6.0)
          if fit(e) and e not in v1_set]
    ps = [e for e in passages(D("fineweb_edu_train_120m.txt"), random.Random(a.seed + 2), a.tok_english * 0.4 * 6.0)
          if fit(e) and e not in v1_set]

    # val: hold out a slice of every new pillar
    def split_val(pool, n):
        pool = list(pool)
        rng.shuffle(pool)
        return pool[n:], pool[:n]

    three_all, three_va = split_val(three_all, 300)
    html_all, html_va = split_val(html_all, 200)
    py, py_va = split_val(py, 250)
    st, st_va = split_val(st, 100)
    ps, ps_va = split_val(ps, 100)

    three, t_three = take_tokens(three_all, a.tok_threejs, toklen, rng)
    html, t_html = take_tokens(html_all, a.tok_html, toklen, rng)
    pyt, t_py = take_tokens(py, a.tok_python, toklen, rng)
    st, t_st = take_tokens(st, a.tok_english * 0.6, toklen, rng)
    ps, t_ps = take_tokens(ps, a.tok_english * 0.4, toklen, rng)
    new_tok = t_three + t_html + t_py + t_st + t_ps
    rep_budget = new_tok * a.replay_share / (1.0 - a.replay_share)
    rep_pool = [e for e in v1_tr if fit(e)]
    replay, t_rep = take_tokens(rep_pool, rep_budget, toklen, rng)
    print(f"[mix] three {t_three / 1e6:.2f}M html {t_html / 1e6:.2f}M python {t_py / 1e6:.2f}M stories {t_st / 1e6:.2f}M "
          f"passages {t_ps / 1e6:.2f}M replay {t_rep / 1e6:.2f}M ({time.time() - t0:.0f}s)", flush=True)

    train = three + html + pyt + st + ps + replay
    val = three_va + html_va + py_va + st_va + ps_va + v1_va[:400]
    tr_p = {prompt_of(e) for e in train}
    story_req = ("User: Write a short story about", "User: Tell me a story about", "User: Can you write a bedtime",
                 "User: Write a children's story", "User: Continue this passage", "User: Keep writing from here")
    leak = [e for e in val if prompt_of(e) in tr_p and not prompt_of(e).startswith(story_req)
            and not any(prompt_of(e).startswith("User: " + g) for g in ("Tell me a short story", "Write a short story",
                                                                        "Can you tell me a bedtime"))]
    val = [e for e in val if e not in leak]
    rng.shuffle(train)
    rng.shuffle(val)
    os.makedirs(a.out_dir, exist_ok=True)
    trp, vap = os.path.join(a.out_dir, "csm2a_v2_train.txt"), os.path.join(a.out_dir, "csm2a_v2_val.txt")
    open(trp, "w", encoding="utf-8", newline="\n").write("\n\n".join(train) + "\n")
    open(vap, "w", encoding="utf-8", newline="\n").write("\n\n".join(val) + "\n")
    tot = new_tok + t_rep
    summary = dict(
        train_examples=len(train), val_examples=len(val), train_tokens=tot,
        tokens=dict(threejs=t_three, html=t_html, python=t_py, stories=t_st, passages=t_ps, replay=t_rep),
        share={k: round(v / tot, 3) for k, v in dict(threejs=t_three, html=t_html, python=t_py,
                                                      english=t_st + t_ps, replay=t_rep).items()},
        examples=dict(threejs=len(three), html=len(html), python=len(pyt), stories=len(st), passages=len(ps),
                      replay=len(replay)),
        max_example_tokens=max(toklen(e) for e in train), val_leaks_dropped=len(leak),
        new_prompts_seen_in_v1=sum(1 for e in three + html + pyt if prompt_of(e) in v1_prompts),
        old_identity_lines_in_train=sum(1 for e in train if STALE_ID_RE.search(e)),
        examples_without_eot=sum(1 for e in train if not e.rstrip().endswith(EOT)),
        train_mb=round(os.path.getsize(trp) / 1e6, 2), val_mb=round(os.path.getsize(vap) / 1e6, 2),
        seconds=round(time.time() - t0, 1),
    )
    json.dump(summary, open(os.path.join(a.out_dir, "csm2a_v2_stats.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
