# AGENTS.md — `Cosmic` Architecture & Training Lab

## What This Repo Is
**`Cosmic`** is a pure-Rust, zero-PyTorch, zero-`Q × K^T`-attention streaming sequence architecture (`v0.1` → `v0.5`) with a native CUDA/cuBLAS FFI backend (`cuda/cosmic_gpu.cu`). It replaces quadratic self-attention with a **1-token streaming engine**, dual-timescale **Scoped Attention**, a learned **2D Spreadsheet / Grid Context**, a direct-indexed surgical **`knowledge.rs`** recall bus, and native internal **`WIPE`** compaction—enabling **1.024B-parameter** training from scratch on a single **8 GB RTX 4060 Ti** (`4.86 GB` total VRAM).

- **GitHub:** [`TerminalDev-1/Cosmic`](https://github.com/TerminalDev-1/Cosmic) (Apache-2.0)
- **Hugging Face:** [`VoidOSS/Cosmic-v0.5-50M-FineWebEdu`](https://huggingface.co/VoidOSS/Cosmic-v0.5-50M-FineWebEdu)

---

## How to Work Here (Environment & Rules)

1. **Remote GPU Execution (`gpupc`):**
   - Run all CUDA builds, PyTorch baselines, and GPU benchmarks on **`gpupc`** (`NVIDIA GeForce RTX 4060 Ti`, 8 GB VRAM, Windows PowerShell over SSH).
   - **PowerShell 5.1 syntax:** Use `$ErrorActionPreference = 'Stop';` and `;` (NOT `&&`) when chaining local `scp` / `ssh` commands.
   - `matplotlib` is installed on `gpupc` (not on the local laptop), so render charts on `gpupc` and `scp` the PNGs back into `assets/`.

2. **Build & Run:**
   - **Pure-Rust CPU:** `cargo run --release` (zero external Rust crates).
   - **Rust + Native CUDA FFI (on `gpupc`):** `./build_cosmic_gpu.bat` followed by `cargo run --release --features gpu -- --preset <1m..1b> --bpe`.

3. **Scientific Integrity & QA (Non-Negotiable):**
   - **Mandatory Living Changelog:** Whenever you make any architecture change, version bump, optimizer upgrade, or verified benchmark, update `AGENTS.md` (and `README.md` if public-facing) before ending the task.
   - **Zero-leakage causality QA:** Every model variant MUST pass strict causality verification (`past_diff == 0.00e+00`) before trusting any loss or speed metric.
   - **Honest baselines:** Always benchmark against modern `FlashRoPE-TF` (`F.scaled_dot_product_attention(..., is_causal=True)` + RoPE + SwiGLU) and report exact parameter counts, VRAM, and validation BPC transparently—even when a run underperforms (e.g., undertrained `500M` 1-hour run).
   - **Visual QA:** Always inspect every generated chart PNG with `read_file` to verify zero overlapping labels, clipped text, or broken legends before committing or presenting.
   - **Plain-English math explanations:** Always explain math/ML shorthand (`T × T`, `BPC`, `O(1)`, `INT8` block-64 scaling) directly in plain English.

---

## Verified Architecture & Benchmark Changelog (`v0.1` → `v0.5`)

- **`Cosmic v0.1` (Pure-Rust Smoke QA, Laptop CPU, 3.1s):**
  - `79,973` learned params, `past_diff = 0.00e+00`, `16,600+ tok/s` single-core CPU, `val_BPC 6.6392 → 4.1240` in `2.5s`, `34,796/34,796` matched surgical `knowledge.rs` recalls + `@OK` flush acks.
- **`Cosmic v0.2` (16-Core CPU Only on `gpupc`, Zero GPU, 3-Min TinyStories):**
  - `381,489` params (`0.38M`), dual-timescale `ScopedAttention` (`0.55` fast + `0.92` slow), `std::thread::scope` 16-core parallelism.
  - `past_diff = 0.00e+00`, `23.8K tok/s` (`4.28M` tokens, `1,046` steps) → **`FINAL val_BPC = 1.7870`** (`1.7746` at 3.0m), `3,742,998/3,742,998` surgical recalls, `43,817` live native `WIPE` compactions.
- **`Cosmic v0.3` (10.76M Rust + Native CUDA FFI, 3-Min TinyStories vs `FlashRoPE-TF`, RTX 4060 Ti 8 GB):**
  - `10,758,144` params (`L=5, D=384, F=1408, KN_D=96`), BF16 Tensor Core cuBLAS + `V-Optimizer v2` (`41.04 MB`), `3,956.5 MB` VRAM, `past_diff = 0.00e+00`.
  - **`168,064 chars/sec`** (`30.33M` chars in 3.01m — **`1.37×` faster** than `FlashRoPE-TF`'s `123K chars/s`) → **`FINAL val_BPC = 0.8775`** (`0.8713` at 3.00m — beat `FlashRoPE-TF` `0.9353 BPC` by `-0.0578 BPC`!).
- **`Cosmic v0.4` (`~3.06 Bytes/Param` Ultra-Low-VRAM Engine, Live `1.015B` on 8 GB VRAM):**
  - BF16 master weights with IEEE stochastic rounding (`2.0 B/param`) + zero global gradient buffer (`0 B/param`) + **`V-Optimizer v3`** Block-64 `INT8` momentum (`1.06 B/param`, `86.7%` less than FP32 AdamW) + 1-layer BF16 activation checkpointing.
  - `--preset 10m` (`10.76M`): `2.26 GB` VRAM, `125.3K chars/s` (`past_diff=0.00e+00`).
  - `--preset 300m` (`304.34M`): `2.23 GB` VRAM, `7,916 chars/s` (`past_diff=0.00e+00`).
  - `--preset 1b` (`1,015,451,648` params): `4.27 GB` total VRAM, `2,448 chars/s`, `val_BPC 7.0397 → 4.0401` in 30s (`past_diff=0.00e+00`).
- **`Cosmic v0.5` (Pure-Rust 2,048-Vocab BPE + `.ccosmic` Checkpointing + 17-Preset Ladder):**
  - `10M --bpe` (`12.27M`): **`123,300 tok/s` (`217,099 chars/s`, `1.77×` faster than `FlashRoPE-TF`)**, `2.50 GB` VRAM.
  - `300M --bpe` (`309.38M`): **`9,123 tok/s` (`16,063 chars/s`)**, `2.96 GB` VRAM.
  - `1B --bpe` (`1.024B`): **`3,150 tok/s` (`5,547 chars/s`)**, **`4.86 GB` total VRAM** (`val_BPC 6.54 → 3.38` in 30s).
  - **Receipt #1 (`53.43M` 15-Min `FineWeb-Edu` Head-to-Head, `120M` train / `4M` val chars):**
    - `FlashRoPE-TF [50M]` (`53.43M`, PyTorch BF16 + FP32 AdamW): `41,855 tok/s`, `4.95 GB` VRAM (`407.6 MB` AdamW), `val_BPC = 1.5659` at 15.0m (`1.5782` @ step `4,296`).
    - **`Cosmic v0.5 [50M]`** (`53.43M`, Rust + CUDA, Zero Attention): `38,437 tok/s`, **`2.24 GB` VRAM (`2.21×` less)**, **`54.1 MB` `V-Opt v3` (`7.53×` less)**, **`val_BPC = 1.5698`** (@ step `4,224`, beating `FlashRoPE-TF` at equal tokens).
  - **Receipt #2 (4,096-Token Needle-in-a-Haystack Recall, `1,024` unseen queries, 3,500+ token gap):**
    - Pure 1D Recurrent (no `knowledge.rs`, `1.06M`): `1.37%` (`14 / 1,024`)
    - `FlashRoPE-TF` (`O(T²)` FlashAttention, `1.17M`): `1.46%` (`15 / 1,024`)
    - **`Cosmic` Zero-Attn + `knowledge.rs` Bus (`1.06M`, `21` steps):** **`100.00%` (`1,024 / 1,024`)**
  - **1-Hour `500M` `FineWeb-Edu` Cook (`501.81M` params):** `3.45 GB` total VRAM (`6,082 tok/s`, `21.90M` BPE toks, `7,128` steps) → `val_BPC 6.5181 → 1.6115` (`1.6129` final; undertrained for `500M` at `21.9M` tokens, proving `3.45 GB` VRAM headroom for `500M` from-scratch training on an 8 GB GPU).
