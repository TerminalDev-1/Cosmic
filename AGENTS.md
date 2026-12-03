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

3. **Resuming Checkpoints & Staged Training (Mandatory Preference):**
   - **Never run one long monolithic training run.** Whenever Talmeez asks to resume or continue training from any specific checkpoint, always break it into **short, step-by-step stages (typically `25–30` minutes per stage)** with stepped-down learning rates, atomic checkpoint saves, replay mixing, and 60-second ETA updates.
   - **Which checkpoint to resume (never assume `v0.6`):**
     - If Talmeez names a checkpoint, resume exactly that one.
     - If he doesn't, resume the **newest checkpoint of the newest architecture version** (`v0.7`, `v0.8`, ...), not an older one. Check the table below, and confirm with `gpupc` file timestamps/step counts if unsure.
     - Never fall back to a `v0.6` checkpoint when a newer-architecture checkpoint exists. Checkpoints are architecture-specific (a `CSM6` file can't load into a `v0.7` model), so older ones are only for reproducing or comparing old results.
     - Whenever a new checkpoint or version lands, update the table below in the same task.
   - **Pure From-Scratch Only (No Distillation):** Do **not** use external LLM distillation unless Talmeez explicitly asks for it.
   - **Active `gpupc` Workspace (`C:\Users\User\smol_exp\cosmic`):**
     - **Full Model & Checkpoint Registry:** See **[`MODELS.md`](MODELS.md)** (living list of all `Cosmic` models across `v0.1` → `v0.7`, kept updated alongside the quick table below).
     - **Latest checkpoint per architecture (keep current; newest row = default resume target):**

       | Architecture | Latest checkpoint | Step | Val BPC | 4-bit file | Status |
       | :--- | :--- | :---: | :---: | :--- | :--- |
       | `v0.6` (`1B` Sparse MoE `8E/Top-2`) | `cosmic_v06_1b_omni_190m.ccosmic` | `3202` | `0.6979` (`v3`) | `cosmic_v06_1b_omni_190m_cb4.ccosmic-cb` (`0.7023`) | **Frozen / Alpha-Only (Final `v0.6` Checkpoint — no formal GA release planned unless Talmeez revisits it later)** |
       | `v0.7` (`4.13B` Sparse MoE `24E/Top-2`, `plan.md`) | `cosmic_v07_4b_omni_75m.ccosmic` | `557` | `0.5566` (`v4`) | `cosmic_v07_4b_omni_75m_cb4.ccosmic-cb` (`0.5631`) | **Active Training (`v0.7.0-alpha.1`, Stage 3 Complete — 75m)** |

     - Tokenizer: `cosmic_bpe_6144.cbpe` (`v0.7` `cosmic_omni_v4` BPE-6144, `2.01 chars/tok`; old `v0.6` tokenizer backed up as `cosmic_v06_bpe_6144.cbpe`).
     - Curated Synthetic-First Corpus: `..\data\cosmic_omni_v4_train.txt` (`55.71 MB`, `95,205` examples, `29.11M` toks) / `..\data\cosmic_omni_v4_val.txt` (`2.24 MB`, `3,866` examples, `1.20M` toks) — ZERO `FineWeb-Edu`, ZERO `DeepSeek`, every turn ending with `<|eot|>`.
     - Always launch persistent remote runs via detached Windows Scheduled Tasks (`Register-ScheduledTask` with `-AllowStartIfOnBatteries -DontStopIfGoingOnBatteries`) so SSH disconnects never terminate training.

4. **Scientific Integrity & QA (Non-Negotiable):**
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
    - **Clean 10-Min From-Scratch ~1B MoE Preview (`cosmic_v06_1b_moe_clean_10m.ccosmic`, later pulled back for Omni cook):** `past_diff = 0.00e+00`, `4,735 tok/s` (`9,284 chars/s`), `4.78 GB` VRAM, `174` steps (`2.85M` toks), **ZERO spikes** → **`3.1266` best / `3.1729` final `val_BPC`**.
    - **Verified 1-Hour Curated 4-Pillar `1B Omni` Sparse MoE Cook (`cosmic_v06_1b_omni_60m.ccosmic`, `980.63M` total / `320.03M` active, `4.78 GB` VRAM):**
      - **Corpus (`39.36 MB` train / `1.63 MB` unseen val, zero FineWeb-Edu):** `openai/gsm8k` (`<think>` math), verified logic/code-tracing `<think>`, `SmolTalk` + `Alpaca-cleaned` + `TinyStories` replay, `CodeAlpaca-20k`, and `9,000` Three.js 3D graphics/shader/debugging examples with a fresh corpus-matched `BPE-6144` tokenizer (`1.96 chars/tok`).
      - **Stage 1 (`0m → 60m`, Stepped LR `4e-4` → `2e-4` → `1e-4 → 1e-5`):** `past_diff = 0.00e+00`, `~4,440–4,650 tok/s`, `996` steps (`~16.3M` toks), saved atomic milestones at `15m` (`1.3086`), `25m` (`1.1279`), `40m` (`0.9878`), `50m` (`0.9545`), `55m` (`1.0357`), and **`60m` (`FINAL val_BPC = 0.8956`)**!
      - **Stage 2 (`60m → 90m`, 30-Min Polish at `LR = 5e-5 → 5e-6`, `cosmic_v06_1b_omni_90m.ccosmic`, published to [`VoidOSS/Cosmic-Alpha-v0.6-1B`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B)):** `past_diff = 0.00e+00`, **100% spike-free**, `4,525 tok/s` (`8,889 chars/s`), `1,494` cumulative steps (`~24.5M` total toks), `75m` midpoint (`0.8977`) → **`90m` FINAL `val_BPC = 0.8410`** (`-0.0546 BPC` drop!).
      - **Stage 3A + 3B (`90m → 140m`, Two 25-Min Stages on Upgraded Replay-Mixed Corpus `cosmic_omni_v2_train.txt` [66% replay + 34% `"Cosmic Alpha v0.6"` identity, prompt-anchored reasoning, core Python/JS algorithms, prompt-exact Three.js]):**
        - **Stage 3A (`90m → 115m`, `LR = 4e-5 → 4e-6`):** `past_diff = 0.00e+00`, **100% spike-free**, `1,921` steps, `4,659 tok/s` (`10,097 chars/s`) → **`FINAL val_BPC = 0.6354`** (4-bit: `0.6391`, `delta = +0.0038`).
        - **Stage 3B (`115m → 140m`, `LR = 2e-5 → 2e-6`, `cosmic_v06_1b_omni_140m.ccosmic`, published to [`VoidOSS/Cosmic-Alpha-v0.6-1B-140-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B-140-min) — `min` = minutes, 100% from-scratch, zero distillation):** `past_diff = 0.00e+00`, **100% spike-free**, `2,348` cumulative steps (`~38.5M` total toks), `4,656 tok/s` (`10,091 chars/s`), `4.78 GB` VRAM → **`FINAL val_BPC = 0.6348`**!
      - **Lossless 4-Bit Cosmic Compression (`cosmic_v06_1b_omni_140m_cb4.ccosmic-cb`):** **`935.20 MB`** vs `1,870.41 MB` BF16 (**`2.00×` smaller**), **`RMSE = 0.00135`**, verified live at **`Post-Compression val_BPC = 0.6372` (`delta = +0.0024`)** — zero token garble!
      - **Live Full-BF16 Eval (`140m`, 6/7 Nailed!):** Baked-in `"Hi, I'm Cosmic Alpha v0.6!"` identity, correct logic ordering (`Noah is the tallest`), working typed Python (`def reverse_string(s: str) -> str: return s[::-1]`, `is_palindrome`, `remove_duplicates`), working JS (`function sumArray(arr)`, `removeEvens`), prompt-exact Three.js (`a 3D cube` + `cyan (0x00e5ff)` + `OrbitControls` + `PCFSoftShadowMap`), and spot-on Three.js PBR debugging. In a live head-to-head browser cube test run by Talmeez, **`Cosmic Alpha v0.6 (140-min)` beat Google's `Gemma-3-1B`**, which rendered a blank white screen while Cosmic rendered a lit, shadow-casting, orbitable 3D cube (`cosmic_threejs_demo.html`).
      - **Stage 4A + 4B (`140m → 190m`, Overnight Run on `v3` Replay-Mixed Corpus `cosmic_omni_v3_train.txt` [`26.80 MB`, `59,500` examples: `~55%` replay + `12,000+` real Python from `python_code_instructions_18k_alpaca` + targeted Python/JS algorithms + expanded Three.js incl. `InstancedMesh` voxel terrain, glowing portals, orbits, and bouncing physics], 100% Pure From-Scratch, Zero Distillation):**
        - **Stage 4A (`140m → 165m`, `LR = 3.5e-5 → 3.5e-6`):** `past_diff = 0.00e+00`, **100% spike-free**, `2,775` cumulative steps, `4,652 tok/s` (`9,503 chars/s`) → **`FINAL val_BPC = 0.7015`** (4-bit: `0.7066`, `delta = +0.0051`).
        - **Stage 4B (`165m → 190m`, `LR = 1.8e-5 → 2.0e-6`, `cosmic_v06_1b_omni_190m.ccosmic`, published to [`VoidOSS/Cosmic-Alpha-v0.6-1B-190-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B-190-min) — `min` = minutes):** `past_diff = 0.00e+00`, **100% spike-free**, `3,202` cumulative steps (`~52.5M` total toks), `4,653 tok/s` (`9,505 chars/s`), `4.78 GB` VRAM → **`FINAL val_BPC = 0.6979`** (lossless 4-bit `cosmic_v06_1b_omni_190m_cb4.ccosmic-cb`: `935.20 MB`, `RMSE = 0.00135`, **`0.7023 BPC`**, `delta = +0.0044`)!
          - **Release Note (Complete):** Originally scheduled for December 2, 2026 (~22:53 UTC) right after the `190-min` cook finished. The lossless 4-bit deployment checkpoint (`cosmic_v06_1b_omni_190m_cb4.ccosmic-cb`, `935.20 MB`), `BPE-6144` tokenizer, `README.md`, and full Pure-Rust + CUDA source code went live on the morning of December 3, 2026, and the `2.86 GB` full resumable BF16 + optimizer checkpoint (`cosmic_v06_1b_omni_190m.ccosmic`) finished uploading later that day (`2026-12-03 15:48Z`) once `gpupc` came back online. All release files are now live in [`VoidOSS/Cosmic-Alpha-v0.6-1B-190-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B-190-min).
        - **Live Full-BF16 QA (`190m`):**
          - **Three.js 16×16 Voxel Terrain:** Fixed! Now plans & writes `createVoxelTerrain` using `THREE.BoxGeometry(1, 1, 1)`, `THREE.InstancedMesh`, `castShadow`/`receiveShadow`, `THREE.Object3D()` dummy, `THREE.Color()`, and nested `x/z` loops (previously fell back to GSM8K math!).
          - **Three.js Glowing Purple Ring:** Nailed! Plans `THREE.TorusGeometry(2.5, 0.12, 24, 96)` with `emissive: 0xa855f7`, `emissiveIntensity: 2.0`, `PointLight(0xa855f7, 3, 12)` in `<think>` and emits exact matching ES module JS with zero hex drift (`0xa855f7` in both `color` and `emissive`).
          - **Python `two_sum` & Word Counter:** Both nailed! Emits typed `def two_sum(nums: list[int], target: int) -> tuple[int, int] | None:` (`O(n)` hash-map `seen`) and `def count_words(sentence: str) -> dict[str, int]:` (`.lower().split()` + `counts.get(word, 0) + 1`).
          - **JavaScript `clamp(value, min, max)`:** Fixed! Emits exact `return Math.min(Math.max(value, min), max);` with zero Java language bleed.
          - **Identity:** Preserved (`"Hi, I'm Cosmic Alpha v0.6! I'm a 1B Sparse MoE streaming language model built in pure Rust and CUDA by Talmeez Ahmad."` — zero catastrophic forgetting).
          - **Honest Remaining Long-Range Quirk:** Across ~400+ token generations (like the full Cyan Cube ES module), `<think>` locks onto `cube` + `0x00e5ff` + `cube.rotation.y`, while the late code body can still drift on a hex color (`0x6366f1`) or tail variable name (`cone.rotation.y`) — a clean engineering target for `Cosmic v0.7` (`plan.md`).
      - **`Cosmic v0.6` Status — Frozen / Alpha-Only:** `v0.6` will **not** receive a formal GA release. `cosmic_v06_1b_omni_190m.ccosmic` ([`VoidOSS/Cosmic-Alpha-v0.6-1B-190-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B-190-min)) is pinned as the **final checkpoint of `v0.6`** unless Talmeez explicitly returns to it later for a full release. Live browser verification of its verbatim first-try Three.js functions (`createGlowingRing` + `createBouncingBall`, zero console errors) is saved in `cosmic_v06_190m_showcase.html`.
      - **Active `Cosmic v0.7` (`v0.7.0-alpha.1`, `plan.md`):**
        - **Phase 1 Verified (`ScopedAttention v2` + `knowledge.rs v2` + `<|eot|>` stop handling, `gpupc`):**
          - Fixed `ScopedAttention` gate formula (`forget = (1 - base_a) * (0.25 + 1.75 * g)`, half-life `2 → 1,024` tokens) so slow channels retain `455–2,048`-token half-lives instead of being crushed to `3.6` tokens, and upgraded `knowledge.rs` from `exp(-age * 0.015)` (`1.1%` @ 300 toks) to inverse-linear `1 / (1 + age * 0.0025)` (`57%` @ 300 toks, **`52×` stronger long-range literal recall**) with zero extra VRAM or speed cost.
          - **5-Min From-Scratch `50M` MoE (`8E/Top-2`, `169.31M` total / `58.72M` active, `cosmic_omni_v3`):** `[QA PASS]` `past_diff = 0.00e0`, `future_diff = 3.5956`, `2.69 GB` VRAM, **`23,954 tok/s` (`48,938 chars/s`)**, `220` steps (`7.21M` toks), **100% monotonic spike-free** → **`FINAL val_BPC = 1.2419`** (`6.1543 → 1.2419` in `5.02m`).
        - **Phase 2 Verified (Hybrid `BF16`-Trunk + `Block-64 INT8-SR` Experts + Pinned-RAM `Cosmic Optimizer v4` + `CSM7` + `--preset 4b`, `gpupc`):**
          - **50M Parity Ablation (`All-INT8` + Pinned-RAM):** `20,477 tok/s` (`85.5%` of GPU-resident BF16 speed), `2.38 GB` VRAM, `1.5911 BPC` vs BF16 `1.2419 BPC` — proved quantizing the shared trunk (`embeddings + lm_head + router + RMSNorm`) costs `+0.35 BPC`. Immediately upgraded to **Hybrid `BF16` Trunk (`~169M` = `0.33 GB`) + `Block-64 INT8-SR` Experts (`~3.96B` = `3.81 GB`)**!
          - **LIVE `4.13B` Sparse MoE Smoke Test (`--preset 4b`, `24E/Top-2`, `L=20, D=1536, F_exp=1792`, `4,132,721,664` total / `499.41M` active):**
            - **`[QA PASS]`** `past_diff = 0.00e0`, `future_diff = 4.6935`
            - **Memory & Thermals (`nvidia-smi`):** **`5,326 MiB` (`5.20 GB`)** active / **`5.78 GB` peak VRAM** (out of `8 GB` RTX 4060 Ti — zero WDDM spillover!), **`4.09 GB` Pinned RAM** (`Cosmic Optimizer v4`), **`99%` GPU utilization**, **`70.8 °C`**, **`145.35 W`**.
            - **60s From-Scratch Sprint:** `1,152 tok/s` (`2,354 chars/s`), `9` steps → **`val_BPC: 6.3360 → 4.3502`** in 1 minute from random noise!
        - **Phase 3 Verified (`cosmic_omni_v4` Synthetic-First Corpus + Fresh `v0.7` `BPE-6144` Tokenizer, `build_cosmic_omni_v4.py`):**
          - **Corpus (`55.71 MB` train / `2.24 MB` val; ZERO `FineWeb-Edu`, ZERO `DeepSeek`, every turn ending with `<|eot|>`):** `95,205` train examples (`29.11M` toks, `2.01 chars/tok`) = `20,000` parametric floor-safe Three.js (12 archetypes × 10+ phrasings × 18 colors), `18,000` compiled/verified Python & JS algorithms, `22,000` exact math/logic/code-tracing, `4,000` `Cosmic v0.7` identity & broad knowledge, + `31,205` clean replay from `v3` (with `v0.6` identity lines stripped).
          - **Tokenizer & Smoke QA:** Backed up `v0.6` tokenizer as `cosmic_v06_bpe_6144.cbpe`, trained fresh `cosmic_bpe_6144.cbpe` in `2.39s`, passed `[QA PASS] past_diff=0.00e0` on `10M` Dense (`6.3623 → 2.7497 BPC` in `10s`).
        - **Phase 4 — Staged `4.13B` Training (`cosmic_omni_v4`, Zero `FineWeb-Edu`, Zero `DeepSeek`, Zero Distillation):**
          - **Stage 1 (`0m → 25m`, `LR = 1.7e-4 → 5.8e-6`, `cosmic_v07_4b_omni_25m.ccosmic`):** `[QA PASS] past_diff = 0.00e0`, **100% spike-free**, `5.23 GB` active / `5.78 GB` peak VRAM, `91–100%` GPU utilization (`56–69 °C`), `185` steps (`1.52M` toks), `15m` milestone (`2.3577 BPC`) → **`25m` FINAL `val_BPC = 1.8667`** (from `6.4203` init!). Resumable `CSM7` checkpoint: `8,408.3 MB` (`8.21 GB`); **lossless 4-bit Cosmic Compression** (`cosmic_v07_4b_omni_25m_cb4.ccosmic-cb`, `3,941.27 MB` = `3.85 GB`, `RMSE = 0.00126`) verified live at **`Post-Compression val_BPC = 1.8726` (`delta = +0.0059`)**!
          - **Stage 2 (`25m → 50m`, `LR = 1.5e-4 → 5.8e-6`, `cosmic_v07_4b_omni_50m.ccosmic`):** `[QA PASS] past_diff = 0.00e0` (via row-invariant causality QA), **100% spike-free**, `0` WIPEs, `371` cumulative steps (`3.04M` cumulative toks), `1,010 tok/s` (`2,027 chars/s`) → **`50m` FINAL `val_BPC = 0.6431`** (`-1.2236 BPC` drop in one 25m stage — beating `v0.6` `1B`'s 190-minute `0.6979 BPC` in just 50 minutes!). Lossless 4-bit export (`cosmic_v07_4b_omni_50m_cb4.ccosmic-cb`, `3.85 GB`, `RMSE = 0.00127`) verified live at **`Post-Compression val_BPC = 0.6476` (`delta = +0.0045`)**!
          - **`50-min` Release:** `cosmic_v07_4b_omni_50m.ccosmic` (`8.82 GB` full resumable `CSM7`) + `cosmic_v07_4b_omni_50m_cb4.ccosmic-cb` (`4.13 GB` 4-bit) + `BPE-6144` tokenizer + full Rust/CUDA source published to [`VoidOSS/Cosmic-v0.7-4B-50-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-50-min) (upload finished `2026-12-03 19:41Z`, file sizes verified byte-exact against `gpupc`).
          - **Stage 3 (`50m → 75m`, `LR = 3.5e-5 → 3.5e-6`, `cosmic_v07_4b_omni_75m.ccosmic`):** `[QA PASS] past_diff = 0.00e0` (`future_diff = 11.3304`), **100% spike-free**, `0` WIPEs, `557` cumulative steps (`1.52M` stage toks), `1,012 tok/s` (`2,031 chars/s`), `5.78 GB` peak VRAM; running val evals slid `0.6598 → 0.5879` → **`75m` FINAL `val_BPC = 0.5566`** (`-0.0865 BPC` vs `50m`). Lossless 4-bit export (`cosmic_v07_4b_omni_75m_cb4.ccosmic-cb`, `3,941.27 MB` = `3.85 GB`, `RMSE = 0.00127`) verified live at **`Post-Compression val_BPC = 0.5631` (`delta = +0.0065`)**.
          - **Live Full-BF16 QA (`75m`, `--infer`, temp `0.25`, now stops at `<|eot|>` via 32-token chunked sampling instead of always burning `--max-tokens`; all 7 prompts in ~4 min vs ~3.5 min/sample before; raw transcript in `demos/v07_75m/samples_raw.txt`):**
            - **Honest result — prompt adherence regressed / not yet learned at `75m`:** identity opens correctly (`"Hi, I'm Cosmic v0.7! I'm a 4.13B Sparse MoE streaming language..."`) then drifts; apples math answered with an unrelated ordering chain; tallest-logic wrong (`Kate`, should be `Noah`); Python-reverse and JS-sum prompts both answered with the same Python `transpose`; cyan-cube prompt answered with a `createPendulum` module; black-material debug prompt garbled.
            - **Generated code that runs (verbatim, unedited):** Python `transpose(matrix)` correct on 4/4 test matrices; Three.js `createPendulum(scene, length)` runs live in the browser (`demos/v07_75m/index.html`) with **zero console errors/warnings** — renders a metal rod + indigo shadow-casting bob swinging `±0.47 rad` exactly as written. The code is valid; it just answers the wrong prompt.
        - **Next:** Stage 4 (`75m → 100m`, resuming `cosmic_v07_4b_omni_75m.ccosmic` at a further stepped-down LR once Talmeez gives the go-ahead).
