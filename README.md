# Cosmic Transformer

> [!IMPORTANT]
> **WE ARE FULLY BACK IN BUSINESS — Introducing `Cosmic Transformer`!**
>
> Cosmic isn't dead — the **zero-attention experiment (`v0.1` → `v0.7 [Legacy]`)** is dead and buried. We learned the hard way that ripping out real `Q × K^T` attention makes a model forget the prompt, and we proved in `BTT / Universe-LM` that real compressed attention + looped depth works brilliantly on an 8 GB GPU — *until* PyTorch overhead and 100% VRAM residency cap your speed and capacity.
>
> **Now we're combining the best of both worlds into `Cosmic Transformer`** — built **100% in Pure Rust + Native CUDA (zero PyTorch!)** on a single **8 GB RTX 4060 Ti**:
> - **Real Full `T × T` Multi-Head Latent Attention (MLA)** — every token attends directly to every previous token with a `7.2×` smaller compressed KV cache.
> - **Looped Transformer Core (`K = 3` + Adaptive Early Exit)** — `3×` effective reasoning depth *and* `3×` easier PCIe hiding.
> - **Native Integrated Drafting inside the 128-Token Chunked LM-Head** — free lossless self-speculative decode speedup with zero separate draft head and flat VRAM.
> - **Zero `knowledge.rs`, Zero `ScopedAttention`, Zero `2D Grid`, Zero `WIPE`** — all legacy zero-attention crutches permanently deleted.
> - **Hidden-PCIe (`<5%` overhead) + High-Throughput Data Pipeline** — `BF16` GPU-resident spine, `INT8` GPU-resident Sparse MoE experts, `FP32` master weights + optimizer updated asynchronously on the 16-core CPU once per macro-step, document-packed sequences, `16K` BPE, and `mmap` binary shards.
>
> Full post-mortem and architecture blueprint: **[`plan.md`](plan.md)** · All prior checkpoints (`v0.1` → `v0.7 [Legacy]`) stay preserved on Hugging Face and below for full historical transparency.

---

## Legacy Zero-Attention Archive (`Cosmic v0.1` → `v0.7 [Legacy]`)

*The benchmarks and architecture notes below document the archived zero-attention era (`Cosmic v0.1` → `v0.7 [Legacy]`).*

| Model | Parameters | Stack | Total System VRAM |
| :--- | :---: | :--- | :---: |
| `FlashRoPE-TF [50M]` | `53.43M` | PyTorch BF16 + FlashAttn + FP32 AdamW | `4.95 GB` |
| **`Cosmic v0.5 [1B Dense] [Legacy]`** | **`1.024B` (`19.16×` larger)** | **Pure Rust + Native CUDA + `V-Opt v3` (INT8)** | **`4.86 GB` (LESS VRAM)** |
| **`Cosmic v0.6 [1B Sparse MoE] [Legacy]`** | **`980.63M` (`320M` active/tok)** | **Pure Rust + Native CUDA + `Cosmic Opt v4` + `8E/Top-2` MoE** | **`4.78 GB` (`1.68×` faster!)** |

- **Legacy Checkpoints on Hugging Face (Preserved):**
  - `Cosmic v0.7 4B [Legacy]`: [`VoidOSS/Cosmic-v0.7-4B-200-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-200-min)
  - `Cosmic-Alpha-v0.6-1B-190-min [Legacy]`: [`VoidOSS/Cosmic-Alpha-v0.6-1B-190-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B-190-min)
  - `Cosmic-v0.5-50M-FineWebEdu [Legacy]`: [`VoidOSS/Cosmic-v0.5-50M-FineWebEdu`](https://huggingface.co/VoidOSS/Cosmic-v0.5-50M-FineWebEdu)
- **License:** Apache 2.0 — Copyright 2026 Talmeez Ahmad ([`LICENSE`](LICENSE))
- **Community & Conduct:** [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)

---

## Why Cosmic Exists

Standard Transformers pay a quadratic (`T × T`) memory and compute tax to compare every token against every past token, plus massive PyTorch runtime and optimizer overhead (FP32 AdamW alone eats `8 bytes/param` before weights, gradients, or activations).

**Cosmic** throws out both the Transformer attention matrix and the PyTorch stack:
- Written **100% from scratch in pure Rust** (zero `Cargo.toml` dependencies) + a **native CUDA/cuBLAS FFI backend** (`cuda/cosmic_gpu.cu`).
- Replaces `Q × K^T` attention with an `O(1)` streaming state + surgical direct-indexed recall, cutting a `53.43M`-parameter `FineWeb-Edu` run to **`2.24 GB` total VRAM** (`2.21×` less than `FlashRoPE-TF`) while matching its validation BPC and hitting **`100.00%` (`1,024/1,024`)** on 4,096-token Needle-in-a-Haystack recall.
- Compresses total training memory to **`~3.06 bytes/param`**, fitting a live **`1,023,512,576`-parameter (`1.024B`)** training run into **`4.86 GB` total VRAM** on an 8 GB RTX 4060 Ti with zero CPU offloading.

---

## Benchmarks & Charts

All models pass strict zero-leakage causality verification (`past_diff == 0.00e+00`) on a single **NVIDIA RTX 4060 Ti (8 GB VRAM)** at **`$0.00` cloud cost**.

![Cosmic v0.5 vs FlashRoPE-TF Memory Efficiency & 4K Exact Recall](assets/cosmic_vs_flashrope_vram_quality.png)

### 1. 15-Min Head-to-Head on Real `FineWeb-Edu` (`53.43M` params, `120M` train / `4M` val chars, `BPE-2048`)
| Model | Stack | Total VRAM | Optimizer RAM | Val BPC (15m) |
| :--- | :--- | :---: | :---: | :---: |
| `FlashRoPE-TF [50M]` | PyTorch BF16 + FlashAttn + FP32 AdamW | `4.95 GB` | `407.6 MB` | `1.5659` (`1.5782` @ step 4,296) |
| **`Cosmic v0.5 [50M] [Legacy]`** | **Pure Rust + CUDA (Zero Attention)** | **`2.24 GB` (`2.21×` less)** | **`54.1 MB` (`7.53×` less)** | **`1.5698` (@ step 4,224)** |

*At equal tokens (`step 4,224` vs `4,296`), Cosmic beat `FlashRoPE-TF` (`1.5698` vs `1.5782` BPC) while using `2.21×` less total VRAM and `7.53×` less optimizer RAM.*

### 2. 4,096-Token Needle-in-a-Haystack Recall (`receipt2_needle_recall.py`, 1,024 unseen queries, 3,500+ token gap)
| Model | Params | Recall Accuracy |
| :--- | :---: | :---: |
| Pure 1D Recurrent (no `knowledge.rs`) | `1.06M` | `1.37%` (`14 / 1,024`) |
| `FlashRoPE-TF` (`O(T²)` FlashAttention) | `1.17M` | `1.46%` (`15 / 1,024`) |
| **`Cosmic` Zero-Attn + `knowledge.rs` Bus [Legacy]** | **`1.06M`** | **`100.00%` (`1,024 / 1,024`)** |

> **Correction (2026-12-04):** The `100.00%` result above was measured with the PyTorch prototype in `receipt2_needle_recall.py`, which recalls the state *after* the previous occurrence of the current token. The shipped CUDA kernel in `v0.5`–`v0.7` recalled the state *at* the previous occurrence instead, which cannot encode what followed it. Re-running the same probe through the real Rust + CUDA engine (`cosmic --gpu --needle 90`, `1.39M` params, 90 s, 1,024 unseen queries):
>
> | `knowledge.rs` lookup in the CUDA engine | Recall Accuracy |
> | :--- | :---: |
> | Shipped `v0.5`–`v0.7` kernel (`--kn-legacy`) | `1.56%` (`16 / 1,024`, chance = 1/64) |
> | **Fixed induction kernel (default from now on)** | **`100.00%` (`1,024 / 1,024`)** |
>
> Published `v0.5`–`v0.7` checkpoints were trained with the old kernel and still load and evaluate exactly as before (their file headers select it automatically).

---

![Cosmic 1.024B Scaling on 8 GB VRAM & 10M TinyStories Record](assets/cosmic_1b_scaling_and_tinystories.png)

### 3. 3-Min TinyStories 10M-Class Showdown (`~10.7M` params, `40M` train / `2M` val chars)
| Model | Params | Throughput | Val BPC (Lower is Better) |
| :--- | :---: | :---: | :---: |
| `FlashRoPE-TF` | `10.67M` | `123,000 chars/s` | `0.9353 BPC` |
| `VoidNet v3` | `10.91M` | `289,000 chars/s` | `0.9117 BPC` |
| **`Cosmic v0.3 [Legacy]`** | **`10.76M`** | **`168,064 chars/s` (`1.37×` vs TF)** | **`0.8775 BPC` (`-0.0578` vs TF)** |

### 4. Single-8 GB-GPU Scaling Ladder (`--bpe`, RTX 4060 Ti 8 GB)
| Preset | Unique Params | Total VRAM | Throughput |
| :--- | :---: | :---: | :---: |
| `--preset 10m --bpe` | `12.27M` | `2.50 GB` | `123,300 tok/s` (`217,099 chars/s`) |
| `--preset 300m --bpe` | `309.38M` | `2.96 GB` | `9,123 tok/s` (`16,063 chars/s`) |
| `--preset 500m --bpe` | `501.81M` | `3.45 GB` | `6,082 tok/s` (`10,667 chars/s`) |
| `--preset 1b --bpe` | `1.024B` (`1,023,512,576`) | `4.86 GB` | `3,150 tok/s` (`5,547 chars/s`) |

*(Also verified in pure CPU mode on `v0.2`: `381,489` params running on 16 CPU threads at `23.8K tok/s` hit `1.7870 val_BPC` on TinyStories in 3 minutes with zero GPU.)*

---

## How the Architecture Works

1. **One-Token Streaming Engine (`O(1)` input window):** Instead of keeping an ever-growing list of past tokens and comparing all pairs (`T × T`), Cosmic reads **1 token at a time** and immediately flushes it into its compact state.
2. **Scoped Attention (`src/scoped_attention.rs`):** A dual-timescale (`0.55` fast + `0.92` slow) token-kind lookup cache with recency blending so flushed entities remain active in working scope in `O(1)` time.
3. **2D Spreadsheet / Grid Context (`src/grid_context.rs`):** Replaces a flat 1D context tape with a learned 2D `(rows × cols)` grid of cells addressed by soft coordinates—like rows and columns in a spreadsheet.
4. **Direct-Indexed Surgical `knowledge.rs` (`src/knowledge.rs`):** Zero weights, zero inverted index, zero whole-page dumps. It maintains a direct `archive[token_id]` record so the model can dial an exact lookup, read the minimal answer into its scratchpad, and immediately flush with an `@OK` acknowledgment.
5. **Native Internal `WIPE` (`src/wipe.rs`):** Context compaction is a native learned primitive (`@WIPE`) that compacts high-importance grid cells and wipes low-importance noise clean—no external harness summarization required.
6. **`~3.06 Bytes/Param` Ultra-Low-VRAM Engine (`cuda/cosmic_gpu.cu`):**
   - **BF16 master weights** with hardware-grade IEEE stochastic rounding (`2.0 B/param`)
   - **Zero global gradient buffer:** layer-by-layer fused backward + immediate weight update (`0 B/param`)
   - **`V-Optimizer v3`:** Block-64 `INT8` momentum + FP16 block scale + FP16 block RMS (`1.06 B/param` — `86.7%` less than FP32 AdamW)
   - **1-layer BF16 activation checkpointing**
7. **Zero-Dependency Pure-Rust BPE (`src/bpe.rs`):** Trains and caches a 2,048-token subword vocabulary (`0.92s` train / `0.26s` `.cbpe` reload on 40M chars).

---

## Building & Running

### CPU-Only (Pure Rust, Zero Dependencies)
```bash
cargo run --release
```

### GPU Backend (Rust + Native CUDA FFI on Windows)
Requires CUDA Toolkit (`nvcc` + `cublas`) and MSVC Build Tools (`build_cosmic_gpu.bat` / `build.rs`):
```bash
./build_cosmic_gpu.bat
cargo run --release --features gpu -- --preset 50m --bpe
```

### Repo Layout
- `src/` — Pure-Rust core, BPE tokenizer (`bpe.rs`), Scoped Attention, 2D Grid Context, `knowledge.rs`, `WIPE`, and CUDA FFI bindings (`gpu_ffi.rs`)
- `cuda/cosmic_gpu.cu` — Native CUDA/cuBLAS BF16 + `V-Optimizer v3` INT8 training & inference kernels
- `assets/` — Benchmark comparison charts
- `cosmic_architecture.md` — Original living architecture design spec
- `AGENTS.md` — Agent instructions & full verified `v0.1`–`v0.5` changelog
- `download_fineweb_edu.py` — Streams `HuggingFaceFW/fineweb-edu` (`sample-10BT`) splits
- `gen_reasoning_data.py` — Synthetic `<think>...</think>` reasoning dataset generator
- `bench_flashrope_50m_fineweb.py` — PyTorch `FlashRoPE-TF` baseline for Receipt #1
- `receipt2_needle_recall.py` — 4K-token Needle-in-a-Haystack recall probe for Receipt #2
- `publish_cosmic_hf.py` — Hugging Face model card & checkpoint publisher

---

<sub>p.s. it stopped keeping notes. now it travels light. [`CSM-V?`](https://huggingface.co/VoidOSS/CSM-V)</sub>
