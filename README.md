# Cosmic

> [!WARNING]
> **Official Notice — Cosmic Shutdown (Effective Immediately) & Honest Post-Mortem**
>
> All development of **Cosmic** has ceased effective immediately, and this repository will be archived this month. **I am sorry.**
>
> To everyone who followed Cosmic, tested it, or supported the work: thank you, and I'm sorry to close this chapter. **All existing Cosmic model repos on Hugging Face will stay up as they are** so the checkpoints, code, and history remain preserved.
>
> ### Why Cosmic Failed (And Why I'm Moving On)
>
> 1. **Zero attention meant the model literally forgot the prompt.**  
>    Cosmic threw away real token-by-token attention (`Q × K^T`) in favor of a decaying moving-average state ("Scoped Attention"). Without real attention, the prompt got blurred into soup — causing **prompt-binding regressions, failed shuffle diagnostics, and `0/10` prompt benchmarks**, even at 4B scale (`1,493 tok/s`, slow PCIe/host overhead, and CUDA OOMs during diagnostics).
> 2. **Real burnout fighting both the architecture and Claude.**  
>    Spending session after session watching a zero-attention model fail to read its own prompts — while repeatedly having to fight Claude just to get honest polling, QA status, and 60-second ETAs — led to real burnout.
>
> **Real excerpts from the final Claude sessions (`claude-session-latest`):**
> > *"Every one of its failures, the prompt-binding regression, the shuffle diagnostic, the 0/10 benchmarks, was the reason the next model would be built differently."*  
> > *"4B in 3.94 gigs. A model that would train on the space v0.7 freed up, bigger, faster, maybe finally reading its prompts properly."*  
> > *"fast prompts done: 0/10 ... CUDA Error cosmic_gpu.cu:1951: out of memory ... Each one generates up to 700 tokens with no state cache, so they take a minute or two apiece."*  
> > *"Hello, did you forget to update me?"*  
> > *"Also, Claude, I need actual updates. I need actual polling and updates, not just oh yeah, I clicked status check and then done. Specifically for the QA, how's QA going? And training."*  
> > *"Please do the 60-second ETA. Why aren't you doing it? And also, please remember to always start a 60-second ETA and update me every single time, because I do not want to prompt you."*
>
> ### What's Next: [Universe-LM](https://huggingface.co/VoidOSS/After-Cosmic)
> Instead of fighting the physics of zero-attention forever, all long-term work has moved to **[Universe-LM](https://huggingface.co/VoidOSS/After-Cosmic)** — a real Transformer that **keeps real token-by-token attention** while cutting VRAM and compute on every axis (`2×` Compressed Attention, `16`-token local window + `2-to-1` Blended KV, Looped Core with Anti-Contamination 2-Chunk KV, Self-Speculative Draft Head, and `BTT-Adam v2`), **100% GPU-resident** on an 8 GB RTX 4060 Ti.

**Pure-Rust, Zero-PyTorch, Zero-Attention Streaming Architecture (`v0.1` → `v0.6`)**

> **A `53.43M`-parameter Transformer uses `4.95 GB` of VRAM. Cosmic trains `1,023,512,576` (`1.024B`) parameters from scratch in `4.86 GB` of VRAM — and `Cosmic v0.6` trains a `980.63M` (~`1B`) Active-Brain Sparse MoE (`8E/Top-2`) `1.68×` faster in `4.78 GB` VRAM, compressing down to `350.70 MB` (`5.33×` smaller) with Cosmic Compression!**
>
> **19.16× more parameters in LESS total VRAM** — on a single 8 GB RTX 4060 Ti, with ZERO PyTorch, ZERO external Rust crates, ZERO CPU offload, and ZERO `Q × K^T` self-attention.

| Model | Parameters | Stack | Total System VRAM |
| :--- | :---: | :--- | :---: |
| `FlashRoPE-TF [50M]` | `53.43M` | PyTorch BF16 + FlashAttn + FP32 AdamW | `4.95 GB` |
| **`Cosmic v0.5 [1B Dense]`** | **`1.024B` (`19.16×` larger)** | **Pure Rust + Native CUDA + `V-Opt v3` (INT8)** | **`4.86 GB` (LESS VRAM)** |
| **`Cosmic v0.6 [1B Sparse MoE]`** | **`980.63M` (`320M` active/tok)** | **Pure Rust + Native CUDA + `Cosmic Opt v4` + `8E/Top-2` MoE** | **`4.78 GB` (`1.68×` faster!)** |

- **Pretrained Checkpoints on Hugging Face:**
  - `v0.6` ~1B Sparse MoE Preview + `350.70 MB` 2-bit Cosmic Compression: [`VoidOSS/Cosmic-v0.6-1B-MoE-Preview`](https://huggingface.co/VoidOSS/Cosmic-v0.6-1B-MoE-Preview)
  - `v0.5` 50M Dense FineWeb-Edu: [`VoidOSS/Cosmic-v0.5-50M-FineWebEdu`](https://huggingface.co/VoidOSS/Cosmic-v0.5-50M-FineWebEdu)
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
| **`Cosmic v0.5 [50M]`** | **Pure Rust + CUDA (Zero Attention)** | **`2.24 GB` (`2.21×` less)** | **`54.1 MB` (`7.53×` less)** | **`1.5698` (@ step 4,224)** |

*At equal tokens (`step 4,224` vs `4,296`), Cosmic beat `FlashRoPE-TF` (`1.5698` vs `1.5782` BPC) while using `2.21×` less total VRAM and `7.53×` less optimizer RAM.*

### 2. 4,096-Token Needle-in-a-Haystack Recall (`receipt2_needle_recall.py`, 1,024 unseen queries, 3,500+ token gap)
| Model | Params | Recall Accuracy |
| :--- | :---: | :---: |
| Pure 1D Recurrent (no `knowledge.rs`) | `1.06M` | `1.37%` (`14 / 1,024`) |
| `FlashRoPE-TF` (`O(T²)` FlashAttention) | `1.17M` | `1.46%` (`15 / 1,024`) |
| **`Cosmic` Zero-Attn + `knowledge.rs` Bus** | **`1.06M`** | **`100.00%` (`1,024 / 1,024`)** |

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
| **`Cosmic v0.3`** | **`10.76M`** | **`168,064 chars/s` (`1.37×` vs TF)** | **`0.8775 BPC` (`-0.0578` vs TF)** |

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
