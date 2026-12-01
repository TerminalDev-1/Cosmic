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
- **`Cosmic v0.6` (Active-Brain Sparse MoE + `Cosmic Optimizer v4` + Cosmic Compression + `BPE-6144` Speed Overhaul, RTX 4060 Ti 8 GB):**
  - **Engine Upgrades (`cuda/cosmic_gpu.cu`, `src/bpe.rs`, `src/main.rs`):**
    - Renamed `V-Optimizer v3` → **`Cosmic Optimizer v4`** (`CSM6` checkpoint format) with **Zero-VRAM Gradient Accumulation** (`0.00 B/param` extra memory by accumulating micro-batch gradients directly into Block-64 `INT8` momentum before stepping `W` on the final micro-batch).
    - **Active-Brain Sparse MoE (`--experts E --top-k K`):** Splits each layer's SwiGLU core into `E` specialist experts (Top-`K` active per token) with deterministic Tensor Core accumulation (`CUBLAS_COMPUTE_32F_PEDANTIC`) and load-balancing router gradients—keeping 100% Pure Cosmic (`Scoped Attention + 2D Grid + knowledge.rs + WIPE`, zero Transformer attention).
    - **Pure-Speed `gpupc` Overhaul:** `3×` larger BPE vocab (`2,048 → 6,144`, up to `8,192` in `16 KB` on-chip SRAM `int16_t[8192]` for `knowledge.rs`), fused `mem_ug` (`D → 2D`) Tensor Core GEMM, direct `BF16` workspace activations, and eliminated redundant MoE forward passes in backward.
    - **Cosmic Compression (`.ccosmic-cb`, `--export-cb`, formerly "Cosmic Codebook"):** Block-64 custom 4-bit (16-value) or 2-bit (4-value) Lloyd-Max learned palettes with live reload & `val_BPC` verification.
  - **Verified `gpupc` QA & 30s `FineWeb-Edu` Smoke Benchmarks (`BPE-6144`, `Accum=4`):**
    - **`50M | Dense`** (`58.67M` params): `past_diff = 0.00e+00`, **`45,278 tok/s` (`88,769 chars/s` — `+31.2%` faster real text than `v0.5 [50M]`!)**, `2.51 GB` VRAM (`32,768` eff toks/step). **4-bit Cosmic Codebook:** `55.95 MB` vs `111.91 MB` BF16 (`2.00×` smaller), `RMSE = 0.00940`, `Post-Codebook val_BPC = 3.5853` (`delta = -0.0001` — zero quality loss!).
    - **`50M | Sparse MoE 8E/Top-2`** (`169.31M` total, `58.72M` active/tok): `past_diff = 0.00e+00`, **`23,661 tok/s` (`46,389 chars/s`)**, `2.69 GB` VRAM. **2-bit Cosmic Codebook:** `60.55 MB` vs `322.94 MB` BF16 (**`5.33×` smaller!**), `Post-Codebook val_BPC = 3.6102` (`delta = -0.0267`).
    - **`300M | Sparse MoE 8E/Top-2`** (**`980.63M` ≈ `1B` total**, `320.03M` active/tok): `past_diff = 0.00e+00`, **`4,659 tok/s` (`9,134 chars/s` — `1.65×` faster real text than `v0.5 [1B Dense]`!)**, **`4.78 GB` VRAM** (`16,384` eff toks/step). **2-bit Cosmic Codebook:** **`350.70 MB`** vs `1,870.41 MB` BF16 (**`5.33×` smaller!**), `RMSE = 0.02853`.
  - **Verified 25-Min `FineWeb-Edu` Stress-Tests on `gpupc` (`BPE-6144`, `Accum=4`):**
    - **`50M | Sparse MoE 8E/Top-2` (25m, `169.31M` total / `58.72M` active):** `2.69 GB` VRAM, **`24,042 tok/s` (`47,135 chars/s`)**, `1,101` steps (`36.08M` toks), `238.9M` recalls, `44,392` WIPEs → **`val_BPC 6.3671 → 1.8171`** (`FINAL = 1.8347`). Saved `cosmic_v06_50m_moe_25m.ccosmic` (`494.5 MB`); **4-bit Cosmic Codebook** (`161.47 MB`, `2.00×` smaller, `RMSE = 0.00245`) verified live at `val_BPC = 1.8368` (`delta = +0.0022`).
    - **`300M | Sparse MoE 8E/Top-2` (~1B, 25m, `980.63M` total / `320.03M` active):** **`4.78 GB` VRAM**, **`4,747 tok/s` (`9,306 chars/s` — `1.68×` faster real text than `v0.5 [1B Dense]`)**, `435` steps (`7.13M` toks), `75.5M` recalls, `297,586` WIPEs → hit `val_BPC = 2.9757` at `10.54m`, then experienced router logit spikes under `300m`'s `8.0e-4` peak LR (zero NaNs, self-healed to `FINAL val_BPC = 3.4209`). Saved `cosmic_v06_1b_moe_25m.ccosmic` (`2,864.1 MB`); **2-bit Cosmic Codebook** (**`350.70 MB`** vs `1,870.41 MB` BF16 = **`5.33×` smaller**, `RMSE = 0.00977`) verified live at **`val_BPC = 3.3975`** (`delta = -0.0234`).
  - **Verified `v0.6.0` Stability & Cleanup Patch (`gpupc`):**
    - Auto-scaled Sparse MoE LR by `1 / sqrt(E / K)` (`300m 8E/Top-2` → `4.0e-4 → 1.5e-5`), added `--lr` CLI override, added analytical **router z-loss** (`z_alpha = 0.002`) in `moe_router_bwd_logits_kernel`, bumped `Cargo.toml` to `0.6.0`, and cleared all Rust compiler warnings (**0 warnings, 0 errors**).
    - **3-Min ~1B MoE Verification (`980.63M` total / `320.03M` active):** `past_diff = 0.00e+00`, `4,683 tok/s` (`9,181 chars/s`), `4.78 GB` VRAM, **100% monotonic spike-free curve** (`6.5623 → 4.4171 → 3.6025 → 3.5406 → 3.4646 → 3.3988 → 3.3524`, `FINAL val_BPC = 3.3700` — beat the unpatched run by `-0.0332 BPC` in fewer steps!).
    - **Clean 10-Min From-Scratch ~1B MoE Preview (`cosmic_v06_1b_moe_clean_10m.ccosmic`, published to `VoidOSS/Cosmic-v0.6-1B-MoE-Preview`):** `past_diff = 0.00e+00`, `4,735 tok/s` (`9,284 chars/s`), `4.78 GB` VRAM, `174` steps (`2.85M` toks), **ZERO spikes** → **`3.1266` best / `3.1729` final `val_BPC`** (`-0.25 BPC` better than the old spiked 25m run in less than half the time!). **2-bit Cosmic Compression:** **`350.70 MB`** (`5.33×` smaller than BF16, `RMSE = 0.00741`, `Post-Compression val_BPC = 3.2019`, `delta = +0.0290`).
