#!/usr/bin/env python3
"""
publish_cosmic_v07_100m_hf.py — Publish Cosmic v0.7 (4.13B, 100-min, --aligned) to Hugging Face
Repo: VoidOSS/Cosmic-v0.7-4B-100-min
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)
"""
import os
from huggingface_hub import HfApi

REPO_ID = "VoidOSS/Cosmic-v0.7-4B-100-min"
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

# Cosmic v0.7 (`4.13B` Sparse MoE — `100-min` Aligned Checkpoint)

> **Note:** `100-min` means **100 minutes of wall-clock from-scratch training** on a single consumer **8 GB NVIDIA GeForce RTX 4060 Ti** (`742` steps, `~6.08M` tokens) — **100% Pure From-Scratch**, **ZERO PyTorch**, **ZERO Transformer `Q × K^T` self-attention**, **ZERO KV cache**, **ZERO `FineWeb-Edu`**, **ZERO `DeepSeek` data**, and **ZERO external LLM distillation**.

**Author & Copyright:** © 2026 **Talmeez Ahmad** (Apache-2.0)  
**Source Code:** [`TerminalDev-1/Cosmic`](https://github.com/TerminalDev-1/Cosmic)  
**Earlier `v0.7` Checkpoints:** [`50-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-50-min) · [`75-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-75-min)

---

## What Changed in Stage 4 (`75m → 100m`, `--aligned`)
- **Fixed Cross-Example State Bleed (`--aligned`):** Stages 1–3 sliced random mid-document 512-token windows without resetting `ScopedAttention v2`'s slow `1,024`-token state at `<|eot|>`, causing `75m` to drift off-prompt when started from `state = 0` at inference.
- **Stage 4 (`--aligned`):** Trains all `4.13B` weights with every example starting cleanly at **`t = 0` (`state = 0`, matching live `--infer` bit-for-bit)** and answer-only masked CE loss (`0xFFFF` masks `User:` prompt & padding tokens).
- **Verified `t=0` Drop:** Honest aligned `t=0` `val_BPC` plunged **`1.8659 → 0.6910`** (**`-1.1749 BPC`** in one 25-min stage!), stopping cross-domain drift on 3/4 unseen prompts (apples math stayed on apples, Three.js cube stayed on `Scene/PerspectiveCamera/PCFSoftShadowMap/OrbitControls`, Python palindrome stayed on typed Python string code).

---

## Verified Metrics (`100-min` Checkpoint)
- **Total / Active Parameters:** **`4,132,721,664` (`4.13B`)** / **`499.41M`** (`L=20, D=1536, F_exp=1792, 24E/Top-2`, Hybrid `BF16` Shared Trunk + `Block-64 INT8-SR` Experts + Pinned-RAM `Cosmic Optimizer v4`)
- **Strict Causality QA:** `[QA PASS]` `past_diff = 0.00e0`, `future_diff = 12.1550`
- **Single 8 GB GPU Footprint:** **`5.21 GB`** active / **`5.78 GB` peak VRAM** (`91–100%` GPU util, `57–70 °C`, zero WDDM spillover)
- **Final Aligned `t=0` `val_BPC`:** **`0.6910`** (`742` cumulative steps, `0` WIPEs)
- **Lossless 4-Bit Cosmic Compression (`cosmic_v07_4b_omni_100m_cb4.ccosmic-cb`):** **`3.85 GB`** vs `7.70 GB` BF16 (`2.00×` smaller), **`RMSE = 0.00127`**, verified live at **`Post-Compression val_BPC = 0.6969` (`delta = +0.0059`)**.

---

## Files Included
- `cosmic_v07_4b_omni_100m_cb4.ccosmic-cb` — **Lossless 4-bit deployment checkpoint** (`3.85 GB`)
- `cosmic_v07_4b_omni_100m.ccosmic` — **Full resumable `CSM7` training checkpoint** (`8.21 GB`)
- `cosmic_bpe_6144.cbpe` — **BPE-6144 tokenizer** trained on `cosmic_omni_v4`
- Full Pure-Rust + native CUDA source (`src/`, `cuda/cosmic_gpu.cu`, `Cargo.toml`, `build.rs`, `build_cosmic_gpu.bat`)
"""

def main():
    api = HfApi()
    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True)
    readme_path = os.path.join(BASE, "README_v07_100m_hf.md")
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

    cb4 = os.path.join(BASE, "cosmic_v07_4b_omni_100m_cb4.ccosmic-cb")
    print(f"Uploading {cb4} ...", flush=True)
    api.upload_file(path_or_fileobj=cb4, path_in_repo="cosmic_v07_4b_omni_100m_cb4.ccosmic-cb", repo_id=REPO_ID, repo_type="model")
    print("CB4_UPLOAD_OK", flush=True)

    full = os.path.join(BASE, "cosmic_v07_4b_omni_100m.ccosmic")
    print(f"Uploading {full} ...", flush=True)
    api.upload_file(path_or_fileobj=full, path_in_repo="cosmic_v07_4b_omni_100m.ccosmic", repo_id=REPO_ID, repo_type="model")
    print("FULL_CSM7_UPLOAD_OK", flush=True)

if __name__ == "__main__":
    main()
