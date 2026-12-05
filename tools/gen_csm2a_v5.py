"""gen_csm2a_v5.py - new Three.js data for corpus csm2a_v5 (CSM2A-1.5B post-training run 5).
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Built from what CSM2A-1.5B-2026-12-05-2130 got wrong on the held-out fast benchmark:
  * rare task kinds collapse into loops or the wrong template (1000 particles -> "z z z ...", 12x12 voxel terrain ->
    a looping Python "bus" answer, low-poly tree -> a table, mint hover cylinders cut off) -> those kinds are
    oversampled here (compound objects, particles, InstancedMesh, picking, keyboard), see KIND_WEIGHTS;
  * animation ignored (bouncing donuts -> "Animation: static") -> minimal pairs swap the animation far more often;
  * module prompts answered with a whole HTML page (cut off by the length cap) -> format pairs: the SAME object asked
    once as a JavaScript module and once as a complete HTML page, next to each other, so only the request decides
    the format.
Outputs (JSONL {"text", "kind", "checks"}), every code example executed against real three.js
(tools/threejs_harness.mjs) and kept only if it meets its spec:
  csm2a_v5_threejs.jsonl, csm2a_v5_format.jsonl (module + page, consecutive), csm2a_v5_pairs.jsonl (groups of 3),
  csm2a_v5_drills.jsonl.
Prompts in --banned (every earlier CSM2A prompt, benchmarks, QA prompts) are never produced; the benchmark's held-out
shape x animation pairs stay out (generator default). Zero distillation.

  python tools/gen_csm2a_v5.py --three-root <node_modules/three> --banned csm2a_v5_banned.jsonl --out-dir <dir>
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
from build_cosmic_omni_v6 import ATTRS, fn_example, mutate  # noqa: E402
from gen_csm2a_v2_threejs import prompt_of, to_html, verify  # noqa: E402
from gen_csm2a_v4_pairs import make_drills  # noqa: E402

# New phrasings for the rare kinds (none is a benchmark frame; the bench frames stay banned), plus the generic helper
# frames the object functions already use. Wired in through threejs_synth.EXTRA_FN_FRAMES.
NEW_FN_FRAMES = [
    "Hey, can you code {obj} in Three.js for me?",
    "I'm building a Three.js scene and need {obj}. Write it as a function.",
    "Three.js: {obj}. Function please.",
    "Could you put together a Three.js function with {obj}?",
    "Write me a function (Three.js) for {obj}.",
    "My Three.js app needs {obj}. How would you write that function?",
    "Add {obj} to my three.js scene with a helper function",
    "Show me how to build {obj} in Three.js as a reusable function.",
    "need a three.js helper: {obj}",
    "Write a function that takes my Three.js scene and adds {obj}.",
]
T.EXTRA_FN_FRAMES[:] = T.FN_FRAMES + NEW_FN_FRAMES
assert not set(T.EXTRA_FN_FRAMES) & set(T.BENCH_FN_FRAMES)

KIND_WEIGHTS = [
    (T.gen_object_function, 0.22), (T.gen_module, 0.08), (T.gen_compound, 0.16), (T.gen_particles, 0.12),
    (T.gen_instanced, 0.12), (T.gen_picking, 0.09), (T.gen_keyboard, 0.10), (T.gen_lighting, 0.04),
    (T.gen_edit, 0.05), (T.gen_debug, 0.02),
]


def gen_weighted(rng):
    r, acc = rng.random(), 0.0
    for fn, w in KIND_WEIGHTS:
        acc += w
        if r < acc:
            return fn(rng), fn.__name__
    return KIND_WEIGHTS[0][0](rng), KIND_WEIGHTS[0][0].__name__


def batches(n, gen, seen, three_root, work, tag, per=3000):
    """Yield (example, ok) for generated, harness-checked examples until the caller stops; prompts never repeat."""
    while True:
        batch = []
        while len(batch) < per:
            ex, kind = gen(rng_global)
            p = prompt_of(ex["text"])
            if p in seen:
                continue
            seen.add(p)
            ex["gen"] = kind
            batch.append(ex)
        ok = verify(batch, three_root, work, tag)
        yield batch, ok


def make_threejs(n, seen, root, work):
    kept, fail = [], 0
    for batch, ok in batches(n, gen_weighted, seen, root, work, "v5three"):
        for i, ex in enumerate(batch):
            if i not in ok:
                fail += 1
            elif len(kept) < n:
                kept.append(dict(text=ex["text"], kind=ex["gen"], checks=ex["checks"]))
        print(f"  [threejs] kept {len(kept):,}/{n:,} (harness fails {fail:,})", flush=True)
        if len(kept) >= n:
            return kept, fail


def make_format_pairs(n_pairs, seen, root, work):
    kept, fail = [], 0
    for batch, ok in batches(n_pairs, lambda r: (T.gen_module(r), "gen_module"), seen, root, work, "v5fmt"):
        for i, ex in enumerate(batch):
            if i not in ok:
                fail += 1
                continue
            page = to_html(ex, rng_global)
            if page is None or prompt_of(page) in seen or len(kept) >= 2 * n_pairs:
                continue
            seen.add(prompt_of(page))
            kept += [dict(text=ex["text"], kind="format_module", checks=ex["checks"]),
                     dict(text=page, kind="format_page", checks=ex["checks"])]
        print(f"  [format] kept {len(kept) // 2:,}/{n_pairs:,} pairs (harness fails {fail:,})", flush=True)
        if len(kept) >= 2 * n_pairs:
            return kept, fail


def make_pairs(n, seen, root, work):
    """Groups of 3: same sentence and code randomness, one attribute swapped. Animation swaps oversampled."""
    rng = rng_global
    kept, stats = [], dict(groups=0, dropped_groups=0, attrs={})
    while len(kept) < n:
        batch, groups = [], []
        while len(batch) < 3000:
            base = T.make_group_spec(rng)
            s = rng.randrange(1 << 30)
            others = [x for x in ATTRS if x != "anim"]
            if base["layout"] == "single":
                others = [x for x in others if x != "count"]
            attrs = ["anim", rng.choice(others)] if rng.random() < 0.6 else rng.sample(
                ATTRS if base["layout"] != "single" else [x for x in ATTRS if x != "count"], 2)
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
        ok = verify(batch, root, work, "v5pairs")
        for start, attrs in groups:
            if len(kept) >= n:
                break
            stats["groups"] += 1
            if all(i in ok for i in range(start, start + 3)):
                kept += [dict(text=batch[i]["text"], kind="pair", checks=batch[i]["checks"]) for i in range(start, start + 3)]
                for a in attrs:
                    stats["attrs"][a] = stats["attrs"].get(a, 0) + 1
            else:
                stats["dropped_groups"] += 1
        print(f"  [pairs] kept {len(kept):,}/{n:,}", flush=True)
    return kept, stats


def main():
    global rng_global
    ap = argparse.ArgumentParser()
    ap.add_argument("--three-root", required=True)
    ap.add_argument("--banned", required=True, help="JSONL, one banned prompt (JSON string) per line")
    ap.add_argument("--n-three", type=int, default=9000)
    ap.add_argument("--n-format", type=int, default=2200, help="module + page pairs")
    ap.add_argument("--n-pairs", type=int, default=5400, help="minimal-pair examples (multiple of 3)")
    ap.add_argument("--n-drills", type=int, default=4000)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=2026_12_05_11)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    seen = {json.loads(l) for l in open(a.banned, encoding="utf-8") if l.strip()}
    print(f"[banned] {len(seen):,} prompts", flush=True)
    rng_global = random.Random(a.seed)
    three, f1 = make_threejs(a.n_three, seen, a.three_root, a.out_dir)
    fmt, f2 = make_format_pairs(a.n_format, seen, a.three_root, a.out_dir)
    pairs, st = make_pairs(a.n_pairs, seen, a.three_root, a.out_dir)
    drills = make_drills(a.n_drills, rng_global, seen)
    for name, rows in (("threejs", three), ("format", fmt), ("pairs", pairs), ("drills", drills)):
        with open(os.path.join(a.out_dir, f"csm2a_v5_{name}.jsonl"), "w", encoding="utf-8") as fo:
            for r in rows:
                fo.write(json.dumps(r) + "\n")
    kinds = {}
    for r in three:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    json.dump(dict(threejs=len(three), threejs_kinds=kinds, threejs_harness_fail=f1, format_pairs=len(fmt) // 2,
                   format_harness_fail=f2, pairs=len(pairs), pair_stats=st, drills=len(drills), seed=a.seed),
              open(os.path.join(a.out_dir, "csm2a_v5_gen_stats.json"), "w"), indent=2)
    print("done", flush=True)


rng_global = None

if __name__ == "__main__":
    main()
