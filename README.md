# Cosmic

**Pure-Rust, Zero-PyTorch, Zero-Attention Streaming Architecture (`v0.1` → `v0.5`)**

Cosmic is a from-scratch neural sequence architecture and training engine written in **pure Rust** (with zero external Rust crates) plus a **native CUDA C++ FFI backend** (`cuda/cosmic_gpu.cu`). It completely eliminates `Q × K^T` self-attention and PyTorch runtime overhead while training models up to **1.024 billion parameters from scratch on a single 8 GB RTX 4060 Ti** (`4.86 GB` total VRAM).

- **Pretrained Checkpoint (50M FineWeb-Edu):** [`VoidOSS/Cosmic-v0.5-50M-FineWebEdu`](https://huggingface.co/VoidOSS/Cosmic-v0.5-50M-FineWebEdu)
- **License:** Apache 2.0 ([`LICENSE`](LICENSE))

---

## Core Architecture

1. **One-Token Streaming Engine (`O(1)` input window):** Reads one token at a time and flushes it immediately instead of scanning a growing `T × T` history matrix.
2. **Scoped Attention (`src/scoped_attention.rs`):** Dual-timescale `O(1)` token-kind lookup cache with recency blending so flushed entities stay active in scope.
3. **2D Spreadsheet / Grid Context (`src/grid_context.rs`):** Organizes working memory into a learned 2D `(rows × cols)` grid addressed by soft coordinates rather than a flat 1D tape.
4. **Direct-Indexed Surgical `knowledge.rs` (`src/knowledge.rs`):** Zero weights, zero inverted index, zero whole-page dumps — maintains a direct `archive[token_id]` record for `O(1)` surgical lookup, scratchpad read, and immediate `@OK` flush.
5. **Native Internal `WIPE` (`src/wipe.rs`):** Model-controlled garbage collector/compactor on the 2D Grid Context (no external harness summarization).
6. **`~3.06 Bytes/Param` Ultra-Low-VRAM Engine (`cuda/cosmic_gpu.cu`):**
   - BF16 master weights with hardware-grade IEEE stochastic rounding (`2.0 B/param`)
   - Layer-by-layer fused backward + immediate update (`0 B/param` global gradient buffer)
   - **`V-Optimizer v3`**: Block-64 `INT8` momentum + FP16 block scale + FP16 block RMS (`1.06 B/param` — `86.7%` less than FP32 AdamW)
   - 1-layer BF16 activation checkpointing
7. **Zero-Dependency Pure-Rust BPE (`src/bpe.rs`):** Trains and caches a 2,048-token subword vocabulary (`0.92s` train / `0.26s` `.cbpe` reload on 40M chars).

---

## Verified Benchmarks (Single RTX 4060 Ti 8 GB, `$0.00` Cloud Cost)

All models pass strict zero-leakage causality QA (`past_diff == 0.00e+00`).

### 1. 15-Min Head-to-Head on Real `FineWeb-Edu` (`53.43M` params, `120M` train / `4M` val chars, `BPE-2048`)
| Model | Stack | Total VRAM | Optimizer RAM | Val BPC (15m) |
| :--- | :--- | :---: | :---: | :---: |
| `FlashRoPE-TF [50M]` | PyTorch BF16 + FlashAttn + FP32 AdamW | `4.95 GB` | `407.6 MB` | `1.5659` (`1.5782` @ step 4,296) |
| **`Cosmic v0.5 [50M]`** | **Pure Rust + CUDA (Zero Attention)** | **`2.24 GB` (`2.21×` less)** | **`54.1 MB` (`7.53×` less)** | **`1.5698` (@ step 4,224)** |

### 2. 4,096-Token Needle-in-a-Haystack Recall (`receipt2_needle_recall.py`, 1,024 unseen queries, 3,500+ token gap)
| Model | Params | Recall Accuracy |
| :--- | :---: | :---: |
| Pure 1D Recurrent (no `knowledge.rs`) | `1.06M` | `1.37%` (`14 / 1,024`) |
| `FlashRoPE-TF` (`O(T²)` FlashAttention) | `1.17M` | `1.46%` (`15 / 1,024`) |
| **`Cosmic` Zero-Attn + `knowledge.rs` Bus** | **`1.06M`** | **`100.00%` (`1,024 / 1,024`)** |

### 3. Single-8 GB-GPU Scaling Ladder (`--bpe`, RTX 4060 Ti 8 GB)
| Preset | Unique Params | Total VRAM | Throughput |
| :--- | :---: | :---: | :---: |
| `--preset 10m --bpe` | `12.27M` | `2.50 GB` | `123,300 tok/s` (`217,099 chars/s`) |
| `--preset 300m --bpe` | `309.38M` | `2.96 GB` | `9,123 tok/s` (`16,063 chars/s`) |
| `--preset 500m --bpe` | `501.81M` | `3.45 GB` | `6,082 tok/s` (`10,667 chars/s`) |
| `--preset 1b --bpe` | `1.024B` (`1,023,512,576`) | `4.86 GB` | `3,150 tok/s` (`5,547 chars/s`) |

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
- `cosmic_architecture.md` — Original living architecture design spec
- `download_fineweb_edu.py` — Streams `HuggingFaceFW/fineweb-edu` (`sample-10BT`) splits
- `gen_reasoning_data.py` — Synthetic `<think>...</think>` reasoning dataset generator
- `bench_flashrope_50m_fineweb.py` — PyTorch `FlashRoPE-TF` baseline for Receipt #1
- `receipt2_needle_recall.py` — 4K-token Needle-in-a-Haystack recall probe for Receipt #2
- `publish_cosmic_hf.py` — Hugging Face model card & checkpoint publisher
