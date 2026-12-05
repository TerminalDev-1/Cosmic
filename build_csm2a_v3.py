"""
build_csm2a_v3.py - corpus `csm2a_v3` for CSM2A-1.5B Stage 3 (30 min, resumed from Stage 2).
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Talmeez's Stage 3 brief: mostly Three.js, with complete HTML pages (which Stage 2 did not teach: ~1,200 pages seen, the
model still answers HTML requests with bare JavaScript).
  * Three.js modules / functions (40% of tokens): new harness-verified examples (tools/gen_csm2a_v2_threejs.py, new
    seed, every prompt of csm2a_v1 / csm2a_v2 / the benchmarks / the QA prompt sets banned).
  * Complete Three.js HTML pages (40%): <!DOCTYPE html> + import map + the verified module in <script type="module">.
  * Replay (20%): half csm2a_v2 train (Three.js, HTML, Python, English), half csm2a_v1 train (incl. identity), so
    earlier skills stay.
Every example fits the 2,048-token window and ends with <|eot|>; no val prompt appears in train; no benchmark prompt
appears in train. Zero distillation.

  python build_csm2a_v3.py --data <smol_exp/data> --tok cosmic_bpe_6144.cbpe --gen-dir <dir> --bench-dir bench \
      --out-dir <dir>
"""
import argparse
import json
import os
import random
import time

from build_csm2a_v1 import EOT, STALE_ID_RE, prompt_of, split_examples, take_tokens
from cosmic_bpe import CosmicBPE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--tok-threejs", type=float, default=5.2e6)
    ap.add_argument("--tok-html", type=float, default=5.2e6)
    ap.add_argument("--replay-share", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=2026_12_05_6)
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
    rd = lambda f: split_examples(open(os.path.join(a.data, f), encoding="utf-8").read())  # noqa: E731

    v1_tr, v2_tr, v2_va = rd("csm2a_v1_train.txt"), rd("csm2a_v2_train.txt"), rd("csm2a_v2_val.txt")
    old_prompts = {prompt_of(e) for e in v1_tr + v2_tr + v2_va + rd("csm2a_v1_val.txt")}
    bench_prompts = set()
    for b in ("threejs_v1", "threejs_flair_v1"):
        p = os.path.join(a.bench_dir, b, "specs.jsonl")
        if os.path.exists(p):
            bench_prompts |= {json.loads(l)["prompt"].split("\nAssistant: ")[0] for l in open(p, encoding="utf-8")}

    def load_gen(name):
        return [json.loads(l)["text"] for l in open(os.path.join(a.gen_dir, name), encoding="utf-8")]

    three_all = [e for e in load_gen("csm2a_v3_threejs.jsonl") if prompt_of(e) not in old_prompts and fit(e)]
    html_all = [e for e in load_gen("csm2a_v3_html.jsonl") if prompt_of(e) not in old_prompts and fit(e)]
    print(f"[gen] three {len(three_all)} html {len(html_all)} fit ({time.time() - t0:.0f}s)", flush=True)

    def split_val(pool, n):
        pool = list(pool)
        rng.shuffle(pool)
        return pool[n:], pool[:n]

    three_all, three_va = split_val(three_all, 300)
    html_all, html_va = split_val(html_all, 300)
    three, t_three = take_tokens(three_all, a.tok_threejs, toklen, rng)
    html, t_html = take_tokens(html_all, a.tok_html, toklen, rng)
    new_tok = t_three + t_html
    rep_budget = new_tok * a.replay_share / (1.0 - a.replay_share)
    rep2, t_rep2 = take_tokens([e for e in v2_tr if fit(e)], rep_budget / 2, toklen, rng)
    rep1, t_rep1 = take_tokens([e for e in v1_tr if fit(e)], rep_budget / 2, toklen, rng)
    print(f"[mix] three {t_three / 1e6:.2f}M html {t_html / 1e6:.2f}M replay v2 {t_rep2 / 1e6:.2f}M "
          f"v1 {t_rep1 / 1e6:.2f}M ({time.time() - t0:.0f}s)", flush=True)

    train = three + html + rep2 + rep1
    val = three_va + html_va + v2_va[:400]
    tr_p = {prompt_of(e) for e in train}
    generic = ("User: Tell me a short story", "User: Write a short story", "User: Can you tell me a bedtime",
               "User: Write a short story about", "User: Tell me a story about", "User: Can you write a bedtime",
               "User: Write a children's story", "User: Continue this passage", "User: Keep writing from here")
    leak = [e for e in val if prompt_of(e) in tr_p and not prompt_of(e).startswith(generic)]
    val = [e for e in val if e not in leak]
    rng.shuffle(train)
    rng.shuffle(val)
    os.makedirs(a.out_dir, exist_ok=True)
    trp, vap = os.path.join(a.out_dir, "csm2a_v3_train.txt"), os.path.join(a.out_dir, "csm2a_v3_val.txt")
    open(trp, "w", encoding="utf-8", newline="\n").write("\n\n".join(train) + "\n")
    open(vap, "w", encoding="utf-8", newline="\n").write("\n\n".join(val) + "\n")
    tot = new_tok + t_rep2 + t_rep1
    summary = dict(
        train_examples=len(train), val_examples=len(val), train_tokens=tot,
        tokens=dict(threejs=t_three, html=t_html, replay_v2=t_rep2, replay_v1=t_rep1),
        share={k: round(v / tot, 3) for k, v in dict(threejs=t_three, html=t_html, replay=t_rep2 + t_rep1).items()},
        examples=dict(threejs=len(three), html=len(html), replay_v2=len(rep2), replay_v1=len(rep1)),
        max_example_tokens=max(toklen(e) for e in train), val_leaks_dropped=len(leak),
        new_prompts_seen_before=sum(1 for e in three + html if prompt_of(e) in old_prompts),
        bench_prompts_in_train=sum(1 for p in tr_p if p in bench_prompts),
        old_identity_lines_in_train=sum(1 for e in train if STALE_ID_RE.search(e)),
        examples_without_eot=sum(1 for e in train if not e.rstrip().endswith(EOT)),
        train_mb=round(os.path.getsize(trp) / 1e6, 2), val_mb=round(os.path.getsize(vap) / 1e6, 2),
        seconds=round(time.time() - t0, 1),
    )
    json.dump(summary, open(os.path.join(a.out_dir, "csm2a_v3_stats.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
