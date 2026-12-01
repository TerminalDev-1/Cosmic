"""
Publish VoidOSS/Cosmic-v0.6-1B-MoE-Preview to Hugging Face:
  - Resumable CSM6 checkpoint: cosmic_v06_1b_moe_25m.ccosmic (980.63M total / 320.03M active)
  - 2-Bit Cosmic Codebook checkpoint: cosmic_v06_1b_moe_25m_cb2.ccosmic-cb (350.70 MB = 5.33x smaller!)
  - Pure-Rust 6,144-vocab BPE tokenizer: cosmic_bpe_6144.cbpe
  - Full Cosmic v0.6.0 Pure-Rust + Native CUDA source code
"""
import os
from huggingface_hub import HfApi

REPO_ID = "VoidOSS/Cosmic-v0.6-1B-MoE-Preview"

MODEL_CARD = """---
license: apache-2.0
language:
  - en
tags:
  - cosmic
  - zero-attention
  - moe
  - sparse-moe
  - rust
  - cuda
  - fineweb-edu
  - low-vram
  - codebook-compression
  - from-scratch
datasets:
  - HuggingFaceFW/fineweb-edu
---

# Cosmic v0.6 (`980.63M` ≈ `1B` Sparse MoE Preview) — Pure-Rust + Native CUDA

**`Cosmic v0.6`** is a 100% Pure-Rust + Native CUDA, **zero-PyTorch**, **zero-`Q × K^T`-attention**, **zero-KV-cache** streaming architecture with **Active-Brain Sparse MoE (`8E / Top-2`)**, **`Cosmic Optimizer v4`** (Zero-VRAM Gradient Accumulation), and **Cosmic Codebook** block-64 custom palette compression — trained from scratch on a single **8 GB RTX 4060 Ti (`$0.00` cloud cost)**.

- **GitHub Repository:** [`TerminalDev-1/Cosmic`](https://github.com/TerminalDev-1/Cosmic)
- **License:** Apache 2.0 — Copyright 2026 Talmeez Ahmad

---

## Preview Checkpoint Specs (`25-Min` Early Pretraining Preview)

| Property | Value |
| :--- | :--- |
| **Architecture** | `Cosmic v0.6` (`300M \| Sparse MoE 8E/Top-2`, `L=16, D=1280, F_exp=1792, KN_D=128`) |
| **Total Parameters** | **`980,631,040` (`980.63M` ≈ `1B`)** |
| **Active Params / Token** | **`320.03M`** (`Top-2` of `8` specialist SwiGLU experts per layer) |
| **Strict Causality QA** | **`past_diff = 0.00e+00`** (bit-exact zero future-token leakage) |
| **Total GPU VRAM (Training)** | **`4.78 GB`** (`4,898.5 MB` on RTX 4060 Ti 8 GB, zero CPU offload) |
| **Throughput** | **`4,747 tok/s`** (**`9,306 chars/s`** — `1.68×` faster real text than `v0.5 [1B Dense]`) |
| **Tokenizer** | Pure-Rust `BPE-6144` (`cosmic_bpe_6144.cbpe`, `1.96 chars/tok`) |
| **Optimizer** | **`Cosmic Optimizer v4`** (`1.06 B/param` Block-64 INT8 + `0.00 B/param` Grad Accum `Accum=4`) |
| **Training Budget (Preview)** | `25.02 min` (`435` steps, `7.13M` BPE tokens on `FineWeb-Edu`) |
| **Validation BPC** | `6.5623 → 2.9757` best (`3.4209` final; **`3.3975` after 2-bit Codebook reload**, `delta = -0.0234`) |
| **2-Bit Cosmic Codebook Size** | **`350.70 MB`** vs `1,870.41 MB` BF16 (**`5.33×` smaller!**) |

---

## Files Included
- `cosmic_v06_1b_moe_25m_cb2.ccosmic-cb` (**`350.70 MB`**): 2-bit Block-64 custom Lloyd-Max **Cosmic Codebook** compressed checkpoint (`5.33×` smaller than BF16, verified live at `3.3975 BPC`).
- `cosmic_v06_1b_moe_25m.ccosmic` (`2.86 GB`): Full resumable `CSM6` training checkpoint (BF16 weights + `Cosmic Optimizer v4` INT8 state).
- `cosmic_bpe_6144.cbpe`: Pure-Rust 6,144-vocab BPE tokenizer.
- Full `Cosmic v0.6.0` Rust + CUDA source code (`cuda/cosmic_gpu.cu`, `src/*.rs`, `Cargo.toml`, `build.rs`, `build_cosmic_gpu.bat`).

## Build, Resume, or Run Inference Locally (Windows + CUDA)
```powershell
cmd /c build_cosmic_gpu.bat
cargo build --release --features gpu

# Resume cooking from this preview checkpoint (with v0.6.0 auto-scaled LR + router z-loss!):
.\\target\\release\\cosmic.exe --gpu --bpe --vocab 6144 --preset 300m --experts 8 --top-k 2 --accum 4 --resume cosmic_v06_1b_moe_25m.ccosmic <train.txt> <val.txt> 600

# Run live inference only:
.\\target\\release\\cosmic.exe --gpu --bpe --vocab 6144 --preset 300m --experts 8 --top-k 2 --resume cosmic_v06_1b_moe_25m.ccosmic --infer <val.txt>
```

## Honest Limitations (Research Preview)
- This is an **early 25-minute research preview checkpoint** (`7.13M` tokens seen on a `980.63M`-parameter model — heavily undertrained relative to multi-billion-token LLMs).
- It produces common English vocabulary and fragments rather than coherent long-form prose yet; continued pretraining with `v0.6.0`'s router z-loss and auto-scaled `4.0e-4` MoE LR is actively in progress!
"""


def main():
    api = HfApi()
    me = api.whoami()
    print(f"Authenticated as: {me['name']}", flush=True)

    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True)
    with open("README_HF_V06.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(MODEL_CARD)

    uploads = [
        ("README_HF_V06.md", "README.md"),
        ("cosmic_v06_1b_moe_25m_cb2.ccosmic-cb", "cosmic_v06_1b_moe_25m_cb2.ccosmic-cb"),
        ("cosmic_v06_1b_moe_25m.ccosmic", "cosmic_v06_1b_moe_25m.ccosmic"),
        ("cosmic_bpe_6144.cbpe", "cosmic_bpe_6144.cbpe"),
        ("Cargo.toml", "Cargo.toml"),
        ("build.rs", "build.rs"),
        ("build_cosmic_gpu.bat", "build_cosmic_gpu.bat"),
        ("cuda/cosmic_gpu.cu", "cuda/cosmic_gpu.cu"),
        ("src/main.rs", "src/main.rs"),
        ("src/bpe.rs", "src/bpe.rs"),
        ("src/gpu_ffi.rs", "src/gpu_ffi.rs"),
        ("src/core.rs", "src/core.rs"),
        ("src/knowledge.rs", "src/knowledge.rs"),
        ("src/scoped_attention.rs", "src/scoped_attention.rs"),
        ("src/grid_context.rs", "src/grid_context.rs"),
        ("src/wipe.rs", "src/wipe.rs"),
        ("src/tokens.rs", "src/tokens.rs"),
    ]
    for local_path, repo_path in uploads:
        if not os.path.exists(local_path):
            print(f"  [SKIP] Missing {local_path}", flush=True)
            continue
        sz_mb = os.path.getsize(local_path) / (1024 * 1024)
        print(f"  Uploading {local_path} ({sz_mb:.2f} MB) -> {repo_path} ...", flush=True)
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=repo_path,
            repo_id=REPO_ID,
            repo_type="model",
        )
    print(f"\nDONE! Published: https://huggingface.co/{REPO_ID}", flush=True)


if __name__ == "__main__":
    main()
