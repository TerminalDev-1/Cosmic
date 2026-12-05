"""gen_csm2a_v2_threejs.py - fresh harness-verified Three.js examples + complete HTML pages for corpus csm2a_v2.
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Two outputs (JSONL, one {"text", "kind"} per line):
  * threejs: new examples from tools/threejs_synth.py with a new seed (all generator kinds), prompts not in
    `--banned` (csm2a_v1 train/val prompts + benchmark prompts).
  * html:    complete, standalone HTML documents. A full Three.js module (gen_module) is wrapped in
    <!DOCTYPE html> + an import map for three / three/addons + a <script type="module">; the request asks
    for a whole HTML page. The JavaScript inside is exactly the harness-verified module code.
Every code example is executed against real three.js (tools/threejs_harness.mjs) and kept only if it passes.
Zero distillation: everything is generated here from explicit specs.

  python tools/gen_csm2a_v2_threejs.py --three-root <node_modules/three> --banned prompts.txt \
      --n-three 12000 --n-html 6000 --out-dir <dir>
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

EOT = "<|eot|>"
THREE_VER = "0.160.0"
HTML_FRAMES = [
    "Write a complete HTML page with Three.js that renders {obj}{extras}.",
    "Give me a full standalone HTML file (with Three.js) showing {obj}{extras}.",
    "Create a single index.html that uses Three.js to display {obj}{extras}.",
    "make a whole html page with three js: {obj}{extras}",
    "Write an HTML document I can open in the browser: a Three.js scene with {obj}{extras}.",
    "Build a complete web page using Three.js (HTML + module script) with {obj}{extras}.",
]
TITLES = ["Three.js Scene", "Three.js Demo", "3D Scene", "My Three.js Page", "WebGL Scene"]
MOD_RES = [re.compile("^" + re.escape(f).replace(re.escape("{obj}{extras}"), "(?P<rest>.+)") + "$")
           for f in T.MOD_FRAMES]


def prompt_of(text):
    return text.split("\nAssistant: ", 1)[0]


def verify(cands, three_root, work, tag):
    inp, outp = os.path.join(work, f"{tag}_in.jsonl"), os.path.join(work, f"{tag}_out.jsonl")
    with open(inp, "w", encoding="utf-8") as f:
        for i, ex in enumerate(cands):
            if ex["code"]:
                f.write(json.dumps(dict(id=i, kind=ex["kind"], code=ex["code"], fn=ex["fn"], checks=ex["checks"])) + "\n")
    r = subprocess.run(["node", os.path.join(HERE, "threejs_harness.mjs"), inp, outp],
                       env=dict(os.environ, THREE_ROOT=three_root), capture_output=True, text=True)
    if r.returncode != 0 and not os.path.exists(outp):
        raise SystemExit(r.stderr[-800:])
    ok = {i for i, ex in enumerate(cands) if not ex["code"]}  # text-only debugging answers
    for line in open(outp, encoding="utf-8"):
        res = json.loads(line)
        if res["ok"]:
            ok.add(int(res["id"]))
    return ok


def to_html(ex, rng):
    """Module example -> complete HTML page example (same verified code), or None if the prompt is not a module frame."""
    p = prompt_of(ex["text"])[len("User: "):]
    rest = None
    for rx in MOD_RES:
        m = rx.match(p)
        if m:
            rest = m.group("rest")
            break
    if rest is None:
        return None
    think = ex["text"].split("<think>\n", 1)[1].split("\n</think>", 1)[0]
    body = "\n".join(("    " + l) if l else "" for l in ex["code"].split("\n"))
    imports = (f'        "three": "https://unpkg.com/three@{THREE_VER}/build/three.module.js",\n'
               f'        "three/addons/": "https://unpkg.com/three@{THREE_VER}/examples/jsm/"')
    html = "\n".join([
        "<!DOCTYPE html>", '<html lang="en">', "<head>", '  <meta charset="utf-8">',
        f"  <title>{rng.choice(TITLES)}</title>",
        '  <meta name="viewport" content="width=device-width, initial-scale=1">',
        "  <style>", "    body { margin: 0; overflow: hidden; }", "  </style>",
        '  <script type="importmap">', "    {", '      "imports": {', imports, "      }", "    }", "  </script>",
        "</head>", "<body>", '  <script type="module">', body, "  </script>", "</body>", "</html>"])
    prompt = rng.choice(HTML_FRAMES).replace("{obj}{extras}", rest)
    think += ("\nPage: <!DOCTYPE html>, import map for three and three/addons, body margin 0, "
              "the whole scene in one <script type=\"module\">.")
    text = f"User: {prompt}\nAssistant: <think>\n{think}\n</think>\n```html\n{html}\n```\n{EOT}"
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--three-root", required=True)
    ap.add_argument("--banned", required=True, help="file with one banned prompt per line (escaped \\n)")
    ap.add_argument("--n-three", type=int, default=12000)
    ap.add_argument("--n-html", type=int, default=6000)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=2026_12_05_3)
    ap.add_argument("--prefix", default="csm2a_v2", help="output file prefix (csm2a_v2, csm2a_v4, ...)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    if a.banned.endswith(".jsonl"):  # one JSON string per line: survives any character inside a prompt
        seen = {json.loads(l) for l in open(a.banned, encoding="utf-8") if l.strip()}
    else:
        seen = {l.rstrip("\n").replace("\\n", "\n") for l in open(a.banned, encoding="utf-8")}
    print(f"[banned] {len(seen):,} prompts", flush=True)
    rng = random.Random(a.seed)

    def run(n, gen, tag, out_name, transform=None):
        kept, gen_n, fail = [], 0, 0
        with open(os.path.join(a.out_dir, out_name), "w", encoding="utf-8") as fo:
            while len(kept) < n:
                batch = []
                while len(batch) < 3000:
                    ex, kind = gen(rng)
                    gen_n += 1
                    p = prompt_of(ex["text"])
                    if p in seen:
                        continue
                    seen.add(p)
                    ex["gen"] = kind
                    batch.append(ex)
                ok = verify(batch, a.three_root, a.out_dir, tag)
                for i, ex in enumerate(batch):
                    if i not in ok:
                        fail += 1
                        continue
                    text = transform(ex, rng) if transform else ex["text"]
                    if text is None or len(kept) >= n:
                        continue
                    if transform and prompt_of(text) in seen:
                        continue
                    seen.add(prompt_of(text))
                    kept.append(text)
                    fo.write(json.dumps(dict(text=text, kind=tag if transform else ex["gen"], checks=ex["checks"])) + "\n")
                print(f"  [{tag}] kept {len(kept):,}/{n:,} (generated {gen_n:,}, harness fails {fail:,})", flush=True)
        return len(kept), gen_n, fail

    s1 = run(a.n_three, T.generate, "threejs", f"{a.prefix}_threejs.jsonl")
    s2 = run(a.n_html, lambda r: (T.gen_module(r), "gen_module"), "html", f"{a.prefix}_html.jsonl", transform=to_html)
    json.dump(dict(threejs=dict(kept=s1[0], generated=s1[1], harness_fail=s1[2]),
                   html=dict(kept=s2[0], generated=s2[1], harness_fail=s2[2]), three_version=THREE_VER, seed=a.seed),
              open(os.path.join(a.out_dir, f"{a.prefix}_threejs_stats.json"), "w"), indent=2)
    print("done", flush=True)


if __name__ == "__main__":
    main()
