"""
drill_accuracy.py - Does the model copy the request's attributes into its checklist?
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

The prompt-to-checklist drills in cosmic_omni_v6 ("Read this Three.js request carefully and write down exactly
what it needs ...") have answers that are fully determined by the request. This probe generates the checklist
for every drill prompt in a val file and scores each attribute against the reference answer by exact match:
count, shape, colour word, colour hex, material, layout, animation.

  python tools/drill_accuracy.py make  <val.txt> <out_dir>          -> prompts.txt (for --prompts-file) + refs.jsonl
  python tools/drill_accuracy.py score <out_dir> <infer.log> [name] -> per-attribute accuracy (JSON)
"""

import json
import os
import re
import sys

PROMPT_SEP = "<<<COSMIC_PROMPT>>>"
DRILL_PREFIX = "User: Read this Three.js request carefully"

FIELDS = {
    "count": r"Requirements: (\d+) x ",
    "shape": r"Requirements: \d+ x ([a-z][a-z ]*?) -> ",
    "colour": r"; color:? ([^;]+?)(?: -> |;)",  # "color red -> 0x...", "color #c337f5 -> 0x..." or "color: animated hue;"
    "hex": r"; color [^;]+? -> (0x[0-9a-f]{6})",
    "material": r"; material (.+?)\.\n",
    "layout": r"\nLayout: (.+?)\. Animation:",
    "animation": r"Animation: ([^:.(\n]+?)(?::| at | \(|\.)",  # kind only: "spin on y", "bounce", "hue cycles with setHSL"
}


def attrs(text):
    out = {}
    for k, rx in FIELDS.items():
        m = re.search(rx, text)
        out[k] = m.group(1).strip() if m else None
    return out


def split_examples(text):
    for raw in text.replace("\r\n", "\n").split("\n\nUser: "):
        r = raw.strip()
        if not r:
            continue
        r = r if r.startswith("User: ") else "User: " + r
        k = r.find("\nAssistant: ")
        if k > 0:
            yield r[:k + len("\nAssistant: ")], r[k + len("\nAssistant: "):]


def make(src, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    drills = [(p, a) for p, a in split_examples(open(src, encoding="utf-8").read()) if p.startswith(DRILL_PREFIX)]
    with open(os.path.join(out_dir, "prompts.txt"), "w", encoding="utf-8", newline="\n") as f:
        for p, _ in drills:
            f.write(PROMPT_SEP + "\n" + p)
    with open(os.path.join(out_dir, "refs.jsonl"), "w", encoding="utf-8") as f:
        for i, (p, a) in enumerate(drills):
            ref = attrs(a)
            assert all(v is not None for k, v in ref.items() if k != "hex"), (i, a[:200])
            f.write(json.dumps(dict(id=i, prompt=p, answer=a, attrs=ref)) + "\n")
    print(f"{len(drills)} drill prompts written; every reference answer parses (hex only for fixed colours)")


def score(out_dir, log_path, name):
    refs = [json.loads(l) for l in open(os.path.join(out_dir, "refs.jsonl"), encoding="utf-8")]
    log = open(log_path, encoding="utf-8", errors="replace").read()
    samples = {int(m.group(1)): m.group(2) for m in re.finditer(r"<<<COSMIC_SAMPLE (\d+)>>>\n(.*?)\n<<<COSMIC_END>>>", log, re.S)}
    hits = {k: 0 for k in FIELDS}
    all_ok, answered = 0, 0
    for r in refs:
        txt = samples.get(r["id"])
        if txt is None:
            continue
        answered += 1
        gen = attrs(txt[len(r["prompt"]):] if txt.startswith(r["prompt"][:60]) else txt)
        # hex is absent only for "animated hue" objects: then the model must also write no hex
        ok = {k: gen[k] == r["attrs"][k] and (gen[k] is not None or k == "hex") for k in FIELDS}
        for k in FIELDS:
            hits[k] += ok[k]
        all_ok += all(ok.values())
    n = len(refs)
    res = dict(name=name, prompts=n, answered=answered,
               accuracy={k: round(v / n, 4) for k, v in hits.items()},
               mean_attribute_accuracy=round(sum(hits.values()) / (n * len(FIELDS)), 4),
               all_attributes_exact=round(all_ok / n, 4))
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3])
    else:
        score(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "run")
