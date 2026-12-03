# Cosmic v0.7 — 4B Architecture, Long-Range Recall & Generalization Plan

> **Status:** Active Plan (Next Architecture)
> **Predecessor (`Cosmic v0.6`):** **Frozen / Alpha-Only.** `v0.6` will **not** receive a formal GA release; `cosmic_v06_1b_omni_190m.ccosmic` ([`VoidOSS/Cosmic-Alpha-v0.6-1B-190-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B-190-min)) is the **final checkpoint of `v0.6`** unless Talmeez explicitly decides to revisit it in the future for a full release.
> **Copyright:** © 2026 Talmeez Ahmad (Apache-2.0)

---

## 1. What `Cosmic v0.6` Proved — and What `v0.7` Fixes

`Cosmic v0.6` proved that a **pure-Rust, zero-PyTorch, zero-`Q × K^T`-attention `1B` Sparse MoE** can train from scratch on a single `8 GB` RTX 4060 Ti (`4.78 GB` VRAM), hit `0.6979 val_BPC`, export lossless 4-bit weights (`935 MB`), and generate live runnable Three.js scenes that beat `Gemma-3-1B` in head-to-head browser tests.

Live QA on the final `190-min` checkpoint also exposed **4 concrete engineering ceilings** that `v0.7` is designed from the ground up to solve:

| Observed `v0.6` Limitation | Root Cause | `Cosmic v0.7` Fix |
| :--- | :--- | :--- |
| **Long-range drift (~300–400+ tokens)** (e.g., `<think>` locks `0x00e5ff` & `cube`, late code drifts to `0x6366f1` or `cone`) | `ScopedAttention` only has 2 fixed decays (`0.55` fast, `0.92` slow — half-life ~8 tokens, fades by ~50 tokens) and `knowledge.rs` stores only 1 raw token offset | **3-Timescale / Learned-Gate `ScopedAttention v2`** (adds ultra-slow `0.985–0.992` decay, ~100–300 token memory, still `O(1)` per token) + **Multi-Slot `knowledge.rs` v2** |
| **Template drift on paraphrased prompts** (e.g., paraphrased "orbiting moon" / "bouncing red sphere" fell back to memorized Three.js functions) | Only `~52.5M` total training tokens + repetitive synthetic prompt phrasings | **`cosmic_omni_v4` Corpus** with 5–8× prompt-phrasing diversity, broader real open-source code/reasoning/English, and larger `4B` capacity |
| **Runaway next-turn generation** (emits a fake `User:` turn after finishing an answer) | No dedicated end-of-turn stop token | **Dedicated `<|eot|>` Stop Token** baked into tokenizer, corpus, and `--infer` loop |
| **`1B` ceiling on 8 GB VRAM** (`BF16` weights = `2.00 B/param` → `4B` would need `12.24 GB`) | Master weights stored in `BF16` (`2.00 B/param`) + GPU-resident optimizer | **Block-64 `INT8` Master Weights (`1.03 B/param`)** with IEEE stochastic rounding + **Pinned-RAM `Cosmic Optimizer v4`** (`~5.8–6.3 GB` VRAM for `4B`!) |

---

## 2. Hardware Envelope (`gpupc`)
- **GPU:** NVIDIA GeForce RTX 4060 Ti — **`8.0 GB` VRAM** (`~7.0 GB` usable under Windows WDDM)
- **System RAM:** **`16.0 GB`** (`~10–11 GB` usable alongside Windows)
- **CPU:** `16` logical cores
- **PCIe:** `x8` (Gen 4 under load, `~12–14 GB/s`)

Standard PyTorch (`BF16` weights + `FP32` AdamW) requires **`~64 GB` VRAM** for a `4B` model.
`Cosmic v0.6` (`BF16` weights at `2.00 B/param` + `Cosmic Optimizer v4` at `1.06 B/param`) requires **`12.24 GB`** — still larger than an 8 GB GPU.

---

## 3. Core `Cosmic v0.7` Engine & Architecture Upgrades

### A. Block-64 `INT8` Master Weights with IEEE Stochastic Rounding (`1.03 B/param`)
- Apply the same Block-64 `INT8` + per-block `FP16` scale format already proven in `Cosmic Optimizer v4` directly to the **Expert FFN weights** (~90% of a `4B` Sparse MoE).
- Every weight update uses **unbiased stochastic rounding** back to the Block-64 `INT8` grid (eliminating quantization stall).
- During forward/backward, one layer at a time is dequantized on-the-fly into a tiny reusable `BF16` staging buffer right before Tensor Core `cublasGemmEx`.
- **Total `4.0B` Memory Footprint:**
  - Weights (`1.03 B/param`): **`~4.12 GB`** (down from `8.0 GB` BF16)
  - `Cosmic Optimizer v4` (`1.06 B/param`): **`~4.24 GB`**
  - **Combined (`2.09 B/param`):** **`~8.36 GB`** (**`7.6×` smaller** than standard `64 GB` training!)

### B. Memory Placement Strategy (Two Clean Options)

| Strategy | GPU VRAM | System RAM | Mechanics |
| :--- | :---: | :---: | :--- |
| **Option 1: Hot-Weights / Pinned-Optimizer** *(Primary)* | **`~5.8–6.3 GB`** | **`~4.3 GB`** | All `4.0B` Block-64 `INT8` weights stay **100% resident on GPU** (zero PCIe traffic during forward/backward micro-batches). Only `Cosmic Optimizer v4` (`4.24 GB`) lives in pinned RAM (`cudaMallocHost`) and streams layer-by-layer **once per optimizer step** (every `Accum = 4` or `8` micro-batches, `<10%` amortized overhead). |
| **Option 2: Full Async Layer-Streaming** *(Fallback / 6B+ Path)* | **`~3.2–3.8 GB`** | **`~7.8 GB`** | Shared trunk stays resident on GPU (`~0.8 GB`); both Expert weights + optimizer (`~7.7 GB`) live in pinned RAM and double-buffer stream 1 layer ahead over PCIe while GPU computes the current layer. |

### C. Long-Range Context Upgrades (Still 100% Zero `Q × K^T` Attention)
1. **`ScopedAttention v2` (3-Timescale / Per-Channel Learned Decay):**
   - Keep `O(1)` memory per token (zero `T × T` attention matrix), but upgrade from two fixed decays (`0.55`, `0.92`) to a **3-band decay** (`0.55` local syntax + `0.92` phrase/line + **`0.988` long-range plan**) or per-channel learned decay gates so `<think>` decisions (hex colors, variable names, geometry sizes) stay crisp across 500–1,000+ tokens.
2. **`knowledge.rs` v2 (Multi-Slot Identifier Recall):**
   - Expand the direct-indexed on-chip SRAM recall table to keep multiple recent occurrences / bigram hashes, boosting exact recall of hex literals (`0x00e5ff`) and function names (`createVoxelTerrain`).
3. **Clean `<|eot|>` End-of-Turn Token:**
   - Reserve token ID `0` or `vocab - 1` as `<|eot|>` in `BPE-6144` / `BPE-8192` so inference halts cleanly right after the assistant finishes answering (no hallucinated next `User:` prompt).

### D. Target `4B` Sparse MoE Shape & File Formats (`CSM7`)
- **Shape:** `L = 20`, `D = 1536`, `KN_D = 128`, **`16` or `32` Specialist Experts (`Top-2` active per token)** → **`~4.0B` total parameters**, **`~350M–450M` active parameters/token**.
- **Resumable Checkpoint (`CSM7`):** Block-64 `INT8` weights + `Cosmic Optimizer v4` state (`~8.4 GB` on disk).
- **Deployment Export (Cosmic Compression):**
  - **4-bit Primary Deployment (Lossless):** `~2.0 GB` on disk (proven lossless on converged models in `v0.6`).
  - **2-bit Ultra-Compact Export:** `~1.4 GB` on disk (optional ultra-low-footprint tier).

---

## 4. Phased Build & Verification Plan (No Shortcuts)

1. **Phase 1 — Long-Range & `<|eot|>` Core Upgrade (Fast `50M` MoE Validation):**
   - Implement `ScopedAttention v2` (3-band / learned decay) + `<|eot|>` stop token in `cuda/cosmic_gpu.cu` & `src/main.rs`.
   - Pass strict causality QA (`past_diff <= 1e-4` for MoE, `0.0` for Dense; `future_diff > 1.0`).
   - Verify measurable `val_BPC` improvement over `v0.6` on a 5-minute `50M` MoE head-to-head.
2. **Phase 2 — Block-64 `INT8` Master Weights + Pinned `Cosmic Optimizer v4` (`CSM7`):**
   - Implement stochastic-rounded Block-64 `INT8` expert weights + pinned-RAM optimizer streaming (`Option 1`).
   - **Mandatory Parity Gate:** Prove `Block-64 INT8` master weights match `BF16` master weights within **`±0.02 BPC`** on a 5-minute `50M` MoE ablation before scaling to `4B`.
   - **Zero WDDM Spillover Check:** Confirm steady `4B` VRAM `< 6.5 GB` (`Option 1`) or `< 4.0 GB` (`Option 2`) via `nvidia-smi` under sustained training.
3. **Phase 3 — Anti-Template-Drift Synthetic Corpus (`cosmic_omni_v4`):**
   - **Data Policy (Locked by Talmeez):** **Strongly synthetic-first** (high-diversity programmatic & verified synthetic generators across Three.js, Python, JS, reasoning, math, and broad general knowledge). **ZERO `FineWeb-Edu`**, and **ZERO `DeepSeek` data** (unless explicitly needed and approved).
   - Directly fixes the paraphrase drift we saw in the browser test ("orbiting moon" → bouncing ball) by generating **5–8× prompt-phrasing diversity**, parameterized problem spaces (varying colors, geometries, algorithms, edge cases, and multi-step reasoning), and clean `<|eot|>` turn boundaries.
4. **Phase 4 — Staged `4B` Training & Real Release QA Gate:**
   - Train strictly in **short `25–30` minute stages** with stepped-down LRs, atomic checkpoints, replay mixing, and 60-second ETA updates.
   - Before declaring a formal `v0.7` release, pass:
     - Live `.ccosmic` resume & 4-bit `.ccosmic-cb` reload QA.
     - **Paraphrased prompt QA** (must follow novel phrasings, not template-drift).
     - **Live browser Three.js QA** (zero console errors, zero geometry/floor clipping, exact hex/variable fidelity from `<think>` to code).
