"""gen_csm2a_v4_pairs.py - minimal pairs + requirement drills for corpus csm2a_v4 (CSM2A-1.5B Stage 4).
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Stage 3 writes the right format, material and animation but the wrong colour and count (2 orange cones -> 3 red).
These examples only reward reading those attributes:
  * minimal pairs: groups of 3 helper-function examples with the SAME sentence and the same code randomness and exactly
    one attribute swapped (shape, colour, count, animation or material; counts oversampled). Every one is executed
    against real three.js (tools/threejs_harness.mjs) and checked against its spec; a group is kept only if all 3 pass.
  * requirement drills: "what does this request ask for?" -> only the requirements checklist, so every answer token
    depends on the prompt.
Output JSONL lines {"text", "kind", "checks"}; tools/attr_marks.py marks the attribute spans from `checks`.
Prompts in --banned (every earlier CSM2A prompt, benchmarks, QA prompts) are never produced. Zero distillation.

  python tools/gen_csm2a_v4_pairs.py --three-root <node_modules/three> --banned csm2a_v4_banned.jsonl \
      --pairs 6000 --drills 6000 --out-dir <dir>
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import threejs_synth as T  # noqa: E402
from build_cosmic_omni_v5 import prompt_of, verify  # noqa: E402
from build_cosmic_omni_v6 import ATTRS, DRILL_FRAMES, fn_example, mutate  # noqa: E402


def make_pairs(n, rng, three_root, work, seen):
    kept, stats = [], dict(groups=0, dropped_groups=0, attrs={})
    while len(kept) < n:
        batch, groups = [], []
        while len(batch) < 3000:
            base = T.make_group_spec(rng)
            s = rng.randrange(1 << 30)
            if base["layout"] == "single":
                attrs = rng.sample([x for x in ATTRS if x != "count"], 2)
            elif rng.random() < 0.6:  # count and colour are what Stage 3 gets wrong: oversample count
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
            seen.update(ps)
            groups.append((len(batch), attrs))
            batch += exs
        ok, _ = verify(batch, three_root, work, "v4pairs")
        for start, attrs in groups:
            stats["groups"] += 1
            if all(i in ok for i in range(start, start + 3)):
                kept += [dict(text=batch[i]["text"], kind="pair", checks=batch[i]["checks"]) for i in range(start, start + 3)]
                for a in attrs:
                    stats["attrs"][a] = stats["attrs"].get(a, 0) + 1
            else:
                stats["dropped_groups"] += 1
        print(f"  [pairs] kept {len(kept):,}/{n:,}", flush=True)
    return kept[: n - n % 3], stats


def make_drills(n, rng, seen):
    out = []
    while len(out) < n:
        g = T.make_group_spec(rng)
        c = T.group_code(random.Random(rng.random()), g)
        req = rng.choice(T.FN_FRAMES + T.MOD_FRAMES).format(obj=T.group_phrase(rng, g), extras="")
        text = f"User: {rng.choice(DRILL_FRAMES).format(req=req)}\nAssistant: " + "\n".join(c["think"]) + f"\n{T.EOT}"
        p = prompt_of(text)
        if p in seen:
            continue
        seen.add(p)
        out.append(dict(text=text, kind="drill", checks=dict(meshes=c["checks_meshes"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--three-root", required=True)
    ap.add_argument("--banned", required=True, help="JSONL, one banned prompt (JSON string) per line")
    ap.add_argument("--pairs", type=int, default=6000)
    ap.add_argument("--drills", type=int, default=6000)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=2026_12_05_8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    seen = {json.loads(l) for l in open(a.banned, encoding="utf-8") if l.strip()}
    print(f"[banned] {len(seen):,} prompts", flush=True)
    rng = random.Random(a.seed)
    pairs, st = make_pairs(a.pairs, rng, a.three_root, a.out_dir, seen)
    drills = make_drills(a.drills, rng, seen)
    for name, rows in (("csm2a_v4_pairs.jsonl", pairs), ("csm2a_v4_drills.jsonl", drills)):
        with open(os.path.join(a.out_dir, name), "w", encoding="utf-8") as fo:
            for r in rows:
                fo.write(json.dumps(r) + "\n")
    json.dump(dict(pairs=len(pairs), drills=len(drills), pair_stats=st, seed=a.seed),
              open(os.path.join(a.out_dir, "csm2a_v4_pairs_stats.json"), "w"), indent=2)
    print(f"done: {len(pairs)} pair examples ({st['groups']} groups tried, {st['dropped_groups']} dropped), "
          f"{len(drills)} drills", flush=True)


if __name__ == "__main__":
    main()
