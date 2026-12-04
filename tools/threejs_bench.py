"""
threejs_bench.py - Held-out Three.js benchmark for Cosmic (generate prompts, score model outputs).
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

  make : python tools/threejs_bench.py make  --out-dir bench/threejs_v1 --tok cosmic_bpe_6144.cbpe --three-root <three>
  score: python tools/threejs_bench.py score --bench bench/threejs_v1 --log infer.log --three-root <three> --name 125m

Held-out by construction:
  * shape x animation pairs in threejs_synth.HOLDOUT_PAIRS never appear in training data;
  * the request phrasings (BENCH_FN_FRAMES / BENCH_MOD_FRAMES) are never used for training.
Every reference solution is itself executed and must pass, so a prompt is never impossible.

Scoring per prompt (model output is executed against real three.js by tools/threejs_harness.mjs):
  code   - the answer contains a code block
  runs   - the code imports, runs and renders for 40 animation frames without throwing
  pass   - it also meets every requirement in the prompt's spec (shape, color, material, count,
           lighting, nothing sinks through the floor, animation moves, events, resize, ...)
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import threejs_synth as T  # noqa: E402

PROMPT_SEP = "<<<COSMIC_PROMPT>>>"
MIX = [("gen_object_function", 14), ("gen_module", 10), ("gen_compound", 3), ("gen_picking", 3),
       ("gen_particles", 2), ("gen_instanced", 2), ("gen_keyboard", 2), ("gen_lighting", 2), ("gen_edit", 2)]


def run_harness(items, three_root, work, tag):
    inp, outp = os.path.join(work, f"{tag}_in.jsonl"), os.path.join(work, f"{tag}_out.jsonl")
    with open(inp, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    env = dict(os.environ, THREE_ROOT=three_root)
    subprocess.run(["node", os.path.join(HERE, "threejs_harness.mjs"), inp, outp], env=env, check=True,
                   capture_output=True)
    return {json.loads(l)["id"]: json.loads(l) for l in open(outp, encoding="utf-8")}


def cmd_make(a):
    from cosmic_bpe import CosmicBPE
    tok = CosmicBPE(a.tok)
    os.makedirs(a.out_dir, exist_ok=True)
    rng = random.Random(a.seed)
    gens = {f.__name__: f for f, _ in T.GENERATORS}
    specs, seen = [], set()
    for name, n in MIX:
        made = 0
        while made < n:
            ex = gens[name](rng, bench=True)
            p = ex["text"][: ex["text"].find("\nAssistant: ")]
            if p in seen or sum(tok.sft_lengths(ex["text"])) > a.max_tokens:
                continue
            seen.add(p)
            specs.append(dict(id=len(specs), gen=name, prompt=p + "\nAssistant: <think>\n", kind=ex["kind"],
                              fn=ex["fn"], checks=ex["checks"], reference=ex["code"]))
            made += 1
    work = os.path.join(a.out_dir, "work")
    os.makedirs(work, exist_ok=True)
    res = run_harness([dict(id=s["id"], kind=s["kind"], code=s["reference"], fn=s["fn"], checks=s["checks"]) for s in specs],
                      a.three_root, work, "reference")
    bad = [i for i, r in res.items() if not r["ok"]]
    assert not bad, f"reference solutions failed: {[(i, res[i]['errors']) for i in bad]}"
    with open(os.path.join(a.out_dir, "specs.jsonl"), "w", encoding="utf-8") as f:
        for s in specs:
            f.write(json.dumps(s) + "\n")
    with open(os.path.join(a.out_dir, "prompts.txt"), "w", encoding="utf-8", newline="\n") as f:
        for s in specs:
            f.write(PROMPT_SEP + "\n" + s["prompt"])
    print(f"{len(specs)} held-out prompts written; all {len(specs)} reference solutions pass the harness.")


def extract_code(answer):
    m = re.search(r"```(?:javascript|js)?\s*\n(.*?)(?:```|$)", answer, re.S)
    return m.group(1).strip() if m else None


def cmd_score(a):
    specs = [json.loads(l) for l in open(os.path.join(a.bench, "specs.jsonl"), encoding="utf-8")]
    log = open(a.log, encoding="utf-8", errors="replace").read()
    samples = {int(m.group(1)): m.group(2) for m in re.finditer(r"<<<COSMIC_SAMPLE (\d+)>>>\n(.*?)\n<<<COSMIC_END>>>", log, re.S)}
    items, rows = [], []
    for s in specs:
        txt = samples.get(s["id"])
        ans = txt[len(s["prompt"]) - len("<think>\n"):] if txt and txt.startswith(s["prompt"][:40]) else (txt or "")
        code = extract_code(ans) if txt is not None else None
        rows.append(dict(id=s["id"], gen=s["gen"], answered=txt is not None, has_code=code is not None, answer=ans))
        if code:
            items.append(dict(id=s["id"], kind=s["kind"], code=code, fn=s["fn"], checks=s["checks"]))
    work = os.path.join(a.bench, "work")
    os.makedirs(work, exist_ok=True)
    res = run_harness(items, a.three_root, work, f"score_{a.name}") if items else {}
    crash = ("runtime error", "does not export", "never rendered", "no render", "SyntaxError", "import")
    for r in rows:
        h = res.get(r["id"])
        r["pass"] = bool(h and h["ok"])
        r["errors"] = h["errors"] if h else (["no code block"] if r["answered"] else ["no sample"])
        r["runs"] = bool(h) and not any(any(c in e for c in crash) for e in h["errors"])
    n = len(rows)
    summ = dict(name=a.name, prompts=n, answered=sum(r["answered"] for r in rows), has_code=sum(r["has_code"] for r in rows),
                runs=sum(r["runs"] for r in rows), passed=sum(r["pass"] for r in rows), by_gen={})
    for r in rows:
        g = summ["by_gen"].setdefault(r["gen"], dict(n=0, runs=0, passed=0))
        g["n"] += 1
        g["runs"] += r["runs"]
        g["passed"] += r["pass"]
    out = os.path.join(a.bench, f"results_{a.name}.json")
    json.dump(dict(summary=summ, rows=rows), open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(summ, indent=1))
    print(f"[{a.name}] code {summ['has_code']}/{n} | runs {summ['runs']}/{n} | full spec pass {summ['passed']}/{n}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out-dir", required=True)
    m.add_argument("--tok", required=True)
    m.add_argument("--three-root", required=True)
    m.add_argument("--seed", type=int, default=777)
    m.add_argument("--max-tokens", type=int, default=1024)
    s = sub.add_parser("score")
    s.add_argument("--bench", required=True)
    s.add_argument("--log", required=True)
    s.add_argument("--three-root", required=True)
    s.add_argument("--name", required=True)
    a = ap.parse_args()
    cmd_make(a) if a.cmd == "make" else cmd_score(a)


if __name__ == "__main__":
    main()
