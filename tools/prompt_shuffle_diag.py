"""
prompt_shuffle_diag.py - Does the model actually read the prompt? Build correct vs shuffled-prompt val files.
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Splits an --aligned corpus file (User: ... / Assistant: ... examples) into two subsets and writes, for each,
a file with the original prompts and a file where the prompts are deranged (no example keeps its own prompt)
while every answer stays in place:

  drill : "Read this Three.js request carefully ..." checklist drills (answer fully determined by the prompt)
  tjs   : every other example whose prompt mentions Three.js

  python tools/prompt_shuffle_diag.py <val.txt> <out_dir>
  -> <out_dir>/diag_{drill,tjs}_{correct,shuffled}.txt

Then evaluate each file with a 0-second budget (no training steps, just the built-in init + final evals on the
same seeded examples), e.g.
  cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --aligned --batch 3 --seq 768 --resume <ckpt> F F 0
The answer-only loss gap (shuffled - correct) measures how much the model uses the prompt.
"""

import os
import random
import sys


def split_examples(text):
    out = []
    for raw in text.replace("\r\n", "\n").split("\n\nUser: "):
        r = raw.strip()
        if not r:
            continue
        r = r if r.startswith("User: ") else "User: " + r
        k = r.find("\nAssistant: ")
        if k > 0:
            out.append((r[:k], r[k:]))
    return out


def write_pair(out_dir, name, pairs, seed=7):
    prompts = [p for p, _ in pairs]
    answers = [a for _, a in pairs]
    rng = random.Random(seed)
    while True:
        shuffled = prompts[:]
        rng.shuffle(shuffled)
        if all(s != p for s, p in zip(shuffled, prompts)):
            break
    for tag, ps in (("correct", prompts), ("shuffled", shuffled)):
        with open(os.path.join(out_dir, f"diag_{name}_{tag}.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n\n".join(p + a for p, a in zip(ps, answers)) + "\n")
    print(f"{name}: {len(pairs)} examples")


def main():
    src, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    pairs = split_examples(open(src, encoding="utf-8").read())
    drill = [x for x in pairs if x[0].startswith("User: Read this Three.js request carefully")]
    drill_set = set(drill)
    tjs = [x for x in pairs if "three" in x[0].lower() and x not in drill_set]
    write_pair(out_dir, "drill", drill)
    write_pair(out_dir, "tjs", tjs)


if __name__ == "__main__":
    main()
