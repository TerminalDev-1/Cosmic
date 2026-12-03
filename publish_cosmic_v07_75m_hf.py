#!/usr/bin/env python3
"""
publish_cosmic_v07_75m_hf.py - Publish Cosmic v0.7 (4.13B, 75-min) to Hugging Face
Repo: VoidOSS/Cosmic-v0.7-4B-75-min
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)
"""
import os
from huggingface_hub import HfApi

REPO_ID = "VoidOSS/Cosmic-v0.7-4B-75-min"
BASE = r"C:\Users\User\smol_exp\cosmic"

MODEL_CARD = """---
license: apache-2.0
language:
- en
tags:
- cosmic
- rust
- cuda
- moe
- sparse-moe
- zero-attention
- from-scratch
- threejs
- code
---

# Cosmic v0.7 (`4.13B` Sparse MoE — `75-min` Early Preview Checkpoint)

> **Note:** `75-min` means **75 minutes of wall-clock from-scratch training** on a single consumer **8 GB NVIDIA GeForce RTX 4060 Ti** (`557` steps, three 25-minute stages). **100% from scratch**: zero PyTorch, zero Transformer `Q × K^T` self-attention, zero KV cache, zero `FineWeb-Edu`, zero `DeepSeek` data, zero external LLM distillation.

**Author & Copyright:** © 2026 **Talmeez Ahmad** (Apache-2.0)
**Source Code:** [`TerminalDev-1/Cosmic`](https://github.com/TerminalDev-1/Cosmic)

---

## All Cosmic v0.7 Checkpoints

| Checkpoint | Steps | Val BPC (full) | 4-bit Val BPC | Hugging Face |
| :--- | :---: | :---: | :---: | :--- |
| **`75-min` (this repo)** | `557` | **`0.5566`** | **`0.5631`** | [`VoidOSS/Cosmic-v0.7-4B-75-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-75-min) |
| `50-min` | `371` | `0.6431` | `0.6476` | [`VoidOSS/Cosmic-v0.7-4B-50-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-50-min) |

**Earlier Cosmic generations (different architecture, not loadable into v0.7):**
- `v0.6` 1B Sparse MoE: [`190-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B-190-min) (final v0.6) · [`140-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B-140-min) · [`90-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B)
- `v0.5` 50M dense: [`Cosmic-v0.5-50M-FineWebEdu`](https://huggingface.co/VoidOSS/Cosmic-v0.5-50M-FineWebEdu)

---

## Architecture (`Cosmic v0.7.0-alpha.1`)
- **Total Parameters:** **`4,132,721,664` (`4.13B`)** | **Active per token:** **`499.41M`** (`L=20, D=1536, F_exp=1792, 24 experts / Top-2`)
- **One model, hybrid precision:**
  - **Shared trunk (`~169M`, `0.33 GB`):** full `BF16` (embeddings, `lm_head`, router, `RMSNorm`, `ScopedAttention v2`, `knowledge.rs v2`)
  - **24 specialist experts (`~3.96B`, `3.81 GB`):** `Block-64 INT8` weights with unbiased stochastic rounding (`INT8-SR`, `1.03 B/param`)
  - **`Cosmic Optimizer v4` (`4.09 GB`):** pinned system RAM, streamed per tensor
- **Long-range context without attention:** `ScopedAttention v2` (half-lives `2 → 1,024` tokens) + `knowledge.rs v2` direct-indexed recall bus (inverse-linear freshness)
- **Footprint:** `5.78 GB` peak VRAM on an 8 GB GPU

---

## Training (`cosmic_omni_v4`, synthetic-first corpus)
- **Corpus:** `55.71 MB` train (`95,205` verified examples, `29.11M` BPE-6144 tokens) / `2.24 MB` unseen val
- **Stage 1 (`0 → 25m`):** `6.4203 → 1.8667` val BPC (`185` steps)
- **Stage 2 (`25 → 50m`):** `→ 0.6431` (`371` steps)
- **Stage 3 (`50 → 75m`, LR `3.5e-5 → 3.5e-6`):** `→` **`0.5566` final val BPC** (`557` steps, `1,012 tok/s`, zero loss spikes, `0` WIPEs)
- **Causality QA:** `[QA PASS] past_diff = 0.00e0` (zero future-token leakage)
- **Lossless 4-bit Cosmic Compression:** `3.85 GB` vs `7.70 GB` BF16, `RMSE = 0.00127`, verified live at **`0.5631` val BPC** (`delta = +0.0065`)

*BPC = bits per character: how many bits the model needs on average to predict each character of unseen text. Lower is better.*

---

## Honest Status at `75-min`
Live inference on the 7 standard test prompts (temperature `0.25`):
- **The code it writes is valid and runs.** A generated Python `transpose(matrix)` is correct on 4/4 test matrices, and a generated Three.js `createPendulum(scene, length)` module runs in the browser with **zero console errors** (rod + shadow-casting bob swinging exactly as written).
- **Prompt adherence is not there yet.** It often answers a *different* prompt than the one asked: the cyan-cube prompt produced the pendulum, the JS array-sum prompt produced the Python `transpose`, and the "who is tallest" logic answer is wrong. The identity line opens correctly (`"Hi, I'm Cosmic v0.7! I'm a 4.13B Sparse MoE streaming language..."`) and then drifts.

Fixing prompt adherence is the target for Stage 4 (`75 → 100m`) and beyond. Exact completions and the browser demo: [`demos/v07_75m/`](https://github.com/TerminalDev-1/Cosmic/tree/main/demos/v07_75m).

---

## Files Included
- `cosmic_v07_4b_omni_75m_cb4.ccosmic-cb`: **lossless 4-bit deployment checkpoint** (`3.85 GB`)
- `cosmic_v07_4b_omni_75m.ccosmic`: **full resumable `CSM7` training checkpoint** (`8.21 GB`, BF16 trunk + INT8-SR experts + `Cosmic Optimizer v4` state)
- `cosmic_bpe_6144.cbpe`: **BPE-6144 tokenizer** trained on `cosmic_omni_v4`
- Full pure-Rust + native CUDA source (`src/`, `cuda/cosmic_gpu.cu`, `Cargo.toml`, `build.rs`, `build_cosmic_gpu.bat`), including the `--infer` early-stop at `<|eot|>`

## Run It
```
./build_cosmic_gpu.bat
cargo build --release --features gpu
./target/release/cosmic --gpu --bpe --vocab 6144 --preset 4b --infer --resume cosmic_v07_4b_omni_75m.ccosmic --max-tokens 600 <train.txt> <val.txt> 0
```
"""

def main():
    api = HfApi()
    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True)
    readme_path = os.path.join(BASE, "README_v07_75m_hf.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(MODEL_CARD)

    small_files = [
        (readme_path, "README.md"),
        (os.path.join(BASE, "cosmic_bpe_6144.cbpe"), "cosmic_bpe_6144.cbpe"),
        (os.path.join(BASE, "Cargo.toml"), "Cargo.toml"),
        (os.path.join(BASE, "build.rs"), "build.rs"),
        (os.path.join(BASE, "build_cosmic_gpu.bat"), "build_cosmic_gpu.bat"),
        (os.path.join(BASE, "cuda", "cosmic_gpu.cu"), "cuda/cosmic_gpu.cu"),
    ]
    for fn in os.listdir(os.path.join(BASE, "src")):
        if fn.endswith(".rs"):
            small_files.append((os.path.join(BASE, "src", fn), f"src/{fn}"))

    for local_p, repo_p in small_files:
        if os.path.exists(local_p):
            api.upload_file(path_or_fileobj=local_p, path_in_repo=repo_p, repo_id=REPO_ID, repo_type="model")
    print("SMALL_FILES_OK", flush=True)

    cb4 = os.path.join(BASE, "cosmic_v07_4b_omni_75m_cb4.ccosmic-cb")
    print(f"Uploading {cb4} ...", flush=True)
    api.upload_file(path_or_fileobj=cb4, path_in_repo="cosmic_v07_4b_omni_75m_cb4.ccosmic-cb", repo_id=REPO_ID, repo_type="model")
    print("CB4_UPLOAD_OK", flush=True)

    full = os.path.join(BASE, "cosmic_v07_4b_omni_75m.ccosmic")
    print(f"Uploading {full} ...", flush=True)
    api.upload_file(path_or_fileobj=full, path_in_repo="cosmic_v07_4b_omni_75m.ccosmic", repo_id=REPO_ID, repo_type="model")
    print("FULL_CSM7_UPLOAD_OK", flush=True)

if __name__ == "__main__":
    main()
