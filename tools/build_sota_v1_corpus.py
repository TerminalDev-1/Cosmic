#!/usr/bin/env python3
"""
Build `cosmic_tf_sota_v1` — 3-Pillar SOTA Corpus for Cosmic Transformer 1.7B
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Pillars (100% from-scratch / verified synthetic + replay, ZERO FineWeb-Edu, ZERO DeepSeek):
  1. Three.js (~36%): Harness-verified compositional Three.js + GLSL shaders/physics (v5 + v6 flair)
  2. Reasoning (~30%): Multi-step <think> math, logic, algorithms, code-tracing (reasoning + v4)
  3. Tool Calling (~24%): Parameterized <think> + structured JSON <tool_call> (edit_file, read_file,
     run_command, grep_search) with bug fixes across Python, JS, Three.js, and Rust
  4. Identity & Chat Replay (~10%): Cosmic Transformer 1.7B identity + conversational replay
"""

import json
import os
import random

EOT = "<|eot|>"
DATA_DIR = r"C:\Users\User\smol_exp\data"


def load_eot_examples(path: str, max_chars: int = 4200):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    parts = [p.strip() for p in raw.split(EOT) if p.strip()]
    return [p for p in parts if 40 <= len(p) <= max_chars]


def gen_tool_calling_examples(n_train: int = 12000, n_val: int = 400, seed: int = 20261214):
    rng = random.Random(seed)
    bug_templates = [
        ("calc_tax", "amount, rate", "return round(amount * (1 - rate), 2)", "return round(amount * (1 + rate), 2)",
         "Tax should be added to amount (`1 + rate`), not subtracted."),
        ("apply_discount", "price, disc", "return round(price * (1 + disc), 2)", "return round(price * (1 - disc), 2)",
         "Discount should reduce price (`1 - disc`), not increase it."),
        ("get_max", "nums", "return min(nums)", "return max(nums)",
         "Function returns `min(nums)` instead of `max(nums)`."),
        ("sum_to_n", "n", "return sum(range(1, n))", "return sum(range(1, n + 1))",
         "`range(1, n)` excludes `n`; needs `range(1, n + 1)`."),
        ("filter_evens", "items", "return [x for x in items if x % 2 == 1]", "return [x for x in items if x % 2 == 0]",
         "Modulo check selects odd numbers (`== 1`) instead of even numbers (`== 0`)."),
        ("filter_odds", "items", "return [x for x in items if x % 2 == 0]", "return [x for x in items if x % 2 == 1]",
         "Modulo check selects even numbers (`== 0`) instead of odd numbers (`== 1`)."),
        ("clamp_high", "val, hi", "return max(val, hi)", "return min(val, hi)",
         "Upper clamp must use `min(val, hi)`, not `max(val, hi)`."),
        ("clamp_low", "val, lo", "return min(val, lo)", "return max(val, lo)",
         "Lower clamp must use `max(val, lo)`, not `min(val, lo)`."),
        ("reverse_str", "text", "return text[::1]", "return text[::-1]",
         "Slice step `::1` returns the string unchanged; reversing needs `::-1`."),
        ("safe_avg", "vals", "return sum(vals) / len(vals)", "return sum(vals) / len(vals) if vals else 0.0",
         "Empty list raises `ZeroDivisionError`; guard with `if vals else 0.0`."),
        ("is_palindrome", "s", "return s == s[::1]", "return s.lower() == s.lower()[::-1]",
         "Must compare case-insensitively against reversed string `[::-1]`."),
        ("dedupe_keep_order", "seq", "return list(set(seq))", "return list(dict.fromkeys(seq))",
         "`set()` destroys input order; `dict.fromkeys(seq)` preserves order."),
        ("deg_to_rad", "deg", "return deg * 180.0 / 3.14159265", "return deg * 3.14159265 / 180.0",
         "Formula is inverted: radians = degrees * pi / 180."),
        ("lerp", "a, b, t", "return a + (a - b) * t", "return a + (b - a) * t",
         "Direction is reversed: linear interpolation is `a + (b - a) * t`."),
    ]
    dirs = ["src", "app", "lib", "core", "utils", "engine", "math_ops", "pkg"]
    fnames = ["billing.py", "math_utils.py", "helpers.py", "filters.py", "geometry.py", "stats.py", "text_ops.py"]
    three_bugs = [
        ("renderer.shadowMap.enabled = false;", "renderer.shadowMap.enabled = true;",
         "Shadows are disabled on the WebGLRenderer; enable `shadowMap.enabled = true`."),
        ("mesh.position.y = 0;", "mesh.position.y = height / 2;",
         "Box/cylinder centered at `y = 0` clips half underground; lift to `height / 2`."),
        ("camera.position.set(0, 0, 0);", "camera.position.set(0, 4, 8);",
         "Camera is inside the mesh at origin; move back to `(0, 4, 8)` and call `camera.lookAt(0, 0, 0)`."),
        ("new THREE.MeshBasicMaterial({ color: 0x00e5ff })", "new THREE.MeshStandardMaterial({ color: 0x00e5ff, roughness: 0.4, metalness: 0.2 })",
         "MeshBasicMaterial ignores lights and shadows; switch to MeshStandardMaterial."),
    ]
    cmds = [
        ("Run the Python unit tests in `tests/`", "pytest -q tests/"),
        ("Check git status and recent commits", "git status -s && git log -n 5 --oneline"),
        ("Build the Rust release binary with GPU support", "cargo build --release --features gpu"),
        ("Inspect GPU VRAM usage and temperature", "nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu --format=csv"),
        ("Check Node and run the Three.js scene verifier", "node tools/threejs_harness.mjs"),
    ]
    phrasings = [
        "Fix the bug in `{path}` so `{fn}` works properly.",
        "The unit tests for `{fn}` in `{path}` are failing. Inspect and patch it using a tool call.",
        "Please edit `{path}` to fix `{fn}`.",
        "Debug `{path}` and call `edit_file` to fix `{fn}`.",
    ]

    def make_one(idx: int) -> str:
        kind = rng.random()
        if kind < 0.62:
            base_fn, args, buggy, fixed, reason = rng.choice(bug_templates)
            fn = f"{base_fn}_{idx % 97}" if rng.random() < 0.5 else base_fn
            path = f"{rng.choice(dirs)}/{rng.choice(fnames)}"
            code = f"def {fn}({args}):\n    {buggy}\n"
            prompt = rng.choice(phrasings).format(path=path, fn=fn)
            tc = json.dumps({"name": "edit_file", "arguments": {"path": path, "target": buggy, "replacement": fixed}})
            return (
                f"User: {prompt}\n\nFile `{path}`:\n```python\n{code}```\n"
                f"Assistant: <think>\n"
                f"1. Inspect `{fn}({args})` in `{path}`.\n"
                f"2. Root cause: {reason}\n"
                f"3. Patch `{buggy}` -> `{fixed}` via `edit_file`.\n"
                f"</think>\n"
                f"<tool_call>\n{tc}\n</tool_call>"
            )
        elif kind < 0.80:
            buggy, fixed, reason = rng.choice(three_bugs)
            path = f"{rng.choice(['scene', 'demos', 'web'])}/scene_{idx % 40}.js"
            tc = json.dumps({"name": "edit_file", "arguments": {"path": path, "target": buggy, "replacement": fixed}})
            return (
                f"User: Fix the Three.js rendering bug in `{path}`.\n\nSnippet:\n```js\n{buggy}\n```\n"
                f"Assistant: <think>\n"
                f"1. Three.js bug in `{path}`: {reason}\n"
                f"2. Apply targeted `edit_file` replacement.\n"
                f"</think>\n"
                f"<tool_call>\n{tc}\n</tool_call>"
            )
        elif kind < 0.92:
            goal, cmd = rng.choice(cmds)
            tc = json.dumps({"name": "run_command", "arguments": {"command": cmd}})
            return (
                f"User: {goal}.\n"
                f"Assistant: <think>\n"
                f"1. User wants to: {goal}.\n"
                f"2. Execute `{cmd}` using `run_command`.\n"
                f"</think>\n"
                f"<tool_call>\n{tc}\n</tool_call>"
            )
        else:
            sym = rng.choice(["flash_mla_fwd_kernel", "OrbitControls", "createVoxelTerrain", "BpeTokenizer", "cosmic_tf_init"])
            path = rng.choice(["src/main.rs", "cuda/cosmic_gpu.cu", "scene.js", "app/main.py"])
            s_line = rng.randint(1, 200)
            e_line = s_line + rng.randint(40, 120)
            tc = json.dumps({"name": "read_file", "arguments": {"path": path, "start_line": s_line, "end_line": e_line}})
            return (
                f"User: Inspect `{sym}` around lines {s_line}-{e_line} of `{path}` before making changes.\n"
                f"Assistant: <think>\n"
                f"1. Read lines {s_line}-{e_line} of `{path}` to inspect `{sym}` first.\n"
                f"</think>\n"
                f"<tool_call>\n{tc}\n</tool_call>"
            )

    all_ex = [make_one(i) for i in range(n_train + n_val)]
    rng.shuffle(all_ex)
    return all_ex[:n_train], all_ex[n_train:]


def gen_identity_examples(n: int = 1200, seed: int = 999):
    rng = random.Random(seed)
    qa = [
        ("Who are you?",
         "I'm Cosmic Transformer 1.7B, a pure-Rust and CUDA looped Multi-Head Latent Attention Sparse MoE model built from scratch by Talmeez Ahmad."),
        ("What architecture do you use?",
         "I use Cosmic Transformer: full token-to-token Multi-Head Latent Attention (MLA), a K=3 Looped Transformer Core, a 128-token Chunked Integrated Draft LM-Head, and BF16-spine + Block-64 INT8-SR Sparse MoE experts running 100% in GPU VRAM."),
        ("Who created you?",
         "I was built from scratch in pure Rust and native CUDA (zero PyTorch) by Talmeez Ahmad."),
        ("What are you best at?",
         "I specialize in Three.js 3D WebGL scenes & shaders, step-by-step <think> reasoning, and structured JSON tool calling (`edit_file`, `read_file`, `run_command`)."),
        ("Do you use PyTorch or pinned RAM?",
         "Neither! Cosmic Transformer is trained 100% in pure Rust and native CUDA, 100% resident in GPU VRAM with zero PyTorch and zero pinned RAM."),
    ]
    out = []
    for _ in range(n):
        q, a = rng.choice(qa)
        out.append(f"User: {q}\nAssistant: {a}")
    return out


def main():
    rng = random.Random(20261214)
    print("Loading verified source corpora...")
    v5_tr = load_eot_examples(os.path.join(DATA_DIR, "cosmic_omni_v5_train.txt"))
    v5_va = load_eot_examples(os.path.join(DATA_DIR, "cosmic_omni_v5_val.txt"))
    v6_tr = load_eot_examples(os.path.join(DATA_DIR, "cosmic_omni_v6_flair_train.txt"))
    v6_va = load_eot_examples(os.path.join(DATA_DIR, "cosmic_omni_v6_flair_val.txt"))
    rs_tr = load_eot_examples(os.path.join(DATA_DIR, "cosmic_reasoning_train.txt"))
    rs_va = load_eot_examples(os.path.join(DATA_DIR, "cosmic_reasoning_val.txt"))
    v4_tr = load_eot_examples(os.path.join(DATA_DIR, "cosmic_omni_v4_train.txt"))
    v4_va = load_eot_examples(os.path.join(DATA_DIR, "cosmic_omni_v4_val.txt"))

    # Split v5 into Three.js vs non-Three.js replay
    tjs_tr = [x for x in v5_tr if "THREE." in x or "three" in x.lower()] + v6_tr
    tjs_va = [x for x in v5_va if "THREE." in x or "three" in x.lower()] + v6_va

    # Reasoning + Python/JS + general replay from reasoning + v4 (excluding old v4 templates)
    v4_non_tjs_tr = [x for x in v4_tr if "THREE." not in x and "Cosmic v0.7" not in x and "Cosmic Alpha" not in x]
    v4_non_tjs_va = [x for x in v4_va if "THREE." not in x and "Cosmic v0.7" not in x and "Cosmic Alpha" not in x]

    # Tool calling
    tool_tr, tool_va = gen_tool_calling_examples(n_train=14000, n_val=400)
    id_tr = gen_identity_examples(n=1200)
    id_va = gen_identity_examples(n=60, seed=1001)

    rng.shuffle(tjs_tr)
    rng.shuffle(rs_tr)
    rng.shuffle(v4_non_tjs_tr)

    # Balanced SOTA 3-Pillar Mix (~55,000 train examples, ~1,800 val examples):
    #   Three.js: ~20,000 (~36%)
    #   Reasoning + Code: ~16,500 (~30%) (all rs_tr + sampled v4_non_tjs_tr)
    #   Tool Calling: 14,000 (~25%)
    #   Identity + Chat Replay: ~4,500 (~9%)
    mix_tjs = tjs_tr[:20000]
    mix_rs = (rs_tr * 2)[:10000] + v4_non_tjs_tr[:6500]
    mix_chat = id_tr + v4_non_tjs_tr[6500:9800]

    train_all = mix_tjs + mix_rs + tool_tr + mix_chat
    val_all = tjs_va[:600] + rs_va[:400] + v4_non_tjs_va[:400] + tool_va + id_va

    rng.shuffle(train_all)
    rng.shuffle(val_all)

    tr_out = os.path.join(DATA_DIR, "cosmic_tf_sota_v1_train.txt")
    va_out = os.path.join(DATA_DIR, "cosmic_tf_sota_v1_val.txt")
    with open(tr_out, "w", encoding="utf-8") as f:
        f.write(f"\n{EOT}\n".join(train_all) + f"\n{EOT}\n")
    with open(va_out, "w", encoding="utf-8") as f:
        f.write(f"\n{EOT}\n".join(val_all) + f"\n{EOT}\n")

    print(f"BUILT cosmic_tf_sota_v1:")
    print(f"  Train: {len(train_all):,} examples ({os.path.getsize(tr_out)/1e6:.2f} MB) -> {tr_out}")
    print(f"    Three.js={len(mix_tjs):,} | Reasoning/Code={len(mix_rs):,} | ToolCall={len(tool_tr):,} | Identity/Chat={len(mix_chat):,}")
    print(f"  Val:   {len(val_all):,} examples ({os.path.getsize(va_out)/1e6:.2f} MB) -> {va_out}")


if __name__ == "__main__":
    main()
