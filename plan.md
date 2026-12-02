# Cosmic v0.7 — 4B-Parameter Scaling Plan (Single 8 GB RTX 4060 Ti)

> **Status:** Planned (saved for after we validate our curated `Cosmic v0.6` `1B` Sparse MoE cook on Reasoning + English + Three.js + Coding).
> **Copyright:** © 2026 Talmeez Ahmad (Apache-2.0)

---

## 1. Hardware Envelope (`gpupc`)
- **GPU:** NVIDIA GeForce RTX 4060 Ti — **`8.0 GB` VRAM** (`~7.0 GB` usable under Windows WDDM)
- **System RAM:** **`16.0 GB`** (`~10–11 GB` usable alongside Windows)
- **CPU:** `16` logical cores
- **PCIe:** `x8` (Gen 4 under load, `~12–14 GB/s`)

Standard PyTorch (`BF16` weights + `FP32` AdamW) requires **`~64 GB` VRAM** for a `4B` model.
`Cosmic v0.6` (`BF16` weights at `2.00 B/param` + `Cosmic Optimizer v4` at `1.06 B/param`) requires **`12.24 GB`** — still larger than an 8 GB GPU.

---

## 2. Core `Cosmic v0.7` Breakthroughs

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

---

## 3. Target `4B` Sparse MoE Architecture (`v0.7`)
- **Pure-Cosmic Core (Zero Transformer `Q × K^T` Attention):** `Scoped Attention` (dual-timescale) + `2D Grid Context` + `knowledge.rs` direct-indexed recall bus + native `WIPE` compaction.
- **Proposed Shape:** `L = 20`, `D = 1536`, `KN_D = 128`, **`16` or `32` Specialist Experts (`Top-2` active per token)** → **`~4.0B` total parameters**, **`~350M–450M` active parameters/token**.
- **Checkpointing & Compression:**
  - Resumable `CSM7` checkpoint (Block-64 `INT8` weights + `Cosmic Optimizer v4` state).
  - 2-bit **Cosmic Compression** export: `4.0B` compressed down to **`~1.4 GB`** on disk for single-file consumer deployment.

---

## 4. Verification & QA Gate (Before Any Long `4B` Cook)
1. **Strict Causality QA:** Verify zero future-token leakage (`past_diff <= 1e-4` for dynamic MoE, `future_diff > 1.0`).
2. **Stochastic-Rounding Parity Test:** Verify `Block-64 INT8` master weights match `BF16` master weights within `±0.02 BPC` on a 5-minute `50M` MoE ablation before scaling to `4B`.
3. **Zero WDDM Spillover Check:** Confirm steady VRAM `< 6.5 GB` (Option 1) or `< 4.0 GB` (Option 2) with `nvidia-smi` under sustained training.
4. **Live Reload & Inference QA:** Verify `.ccosmic` resume and 2-bit `.ccosmic-cb` live reload produce coherent completions.
