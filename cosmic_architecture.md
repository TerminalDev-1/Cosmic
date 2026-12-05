# `Cosmic` Architecture — Living Design Spec
**Branch:** `main` · **Language:** Pure Rust + Native CUDA FFI (Zero PyTorch, Zero Recycled Attention Layers)  
**Status:** Active (`v0.7.0-alpha.1` — `4.13B` Sparse MoE Live on Single `8 GB` RTX 4060 Ti; `v0.6` Frozen / Alpha-Only)  
**Copyright:** © 2026 Talmeez Ahmad (Apache-2.0)

---

## 1. Core Philosophy
- **Built 100% from scratch in pure Rust:** No PyTorch, no pre-made Transformer attention layers, no recycled architecture hype.
- **Strictly NOT a rule-based AI:** Zero hardcoded human `if/else` language rules. All token prediction, Scoped Attention weighting, and `knowledge.rs` recall/flush decisions are **learned from data**—the Rust systems layer only provides the ultra-fast streaming & paging substrate.
- **No full-history token window:** The engine never scans an ever-growing list of every previous token (`T × T` attention is completely eliminated).

---

## 2. Core Components (So Far)

### 2.1 One-Token Streaming Engine (Immediate Flush)
- At each generation step, the engine only reads **1 current token** (e.g., `"the"` → generates `"fox"` → flushes `"the"` → reads `"fox"` → flushes `"fox"`).
- **Why:** Eliminates the growing `T`-length history window overhead completely, keeping per-step input processing constant `O(1)`.

### 2.2 Pure Numeric Token IDs + `@`-Prefixed Meta Tokens
- Internally, the model does not think in raw text strings—everything is represented as **pure numeric Token IDs** (`u16`).
- Special structural/control metadata tokens are prefixed with **`@`**:
  - Example: `@S1` = Start of Turn (cycling through control/meta slots `@S1`, `@E1`, etc.).
  - Low integer IDs are reserved for `@` meta-tokens; remaining IDs map cleanly to content tokens.

### 2.3 Scoped Attention (Cached Token-Kind Lookup Table)
- **Problem solved:** Pure 1-token flushing alone causes "goldfish memory" (forgetting entities, plot, or context immediately after flushing).
- **Mechanism:** Every time a token is generated and flushed out of the 1-token input window, it is recorded/cached into a **Scoped Attention Lookup Table** organized by **token kind / ID**.
- **How it works during generation:** Instead of scanning every past position `0..T-1`, the model simply queries this compact **Scoped Lookup Table** (`O(1)` lookup in Rust) to recall which token kinds/entities have appeared and remain active in scope.
- **Planned refinement to evaluate:** Storing a tiny **recency / age counter (or decay score)** per entry in the table so the model knows not just *what* appeared, but *how recently* and in what relative order.

### 2.4 `knowledge.rs` — Direct-Indexed Surgical Token Archive & Recall Bus (No Weights, No Inverted Index)
- **No weights & no inverted index inside `knowledge.rs`:** It is a pure-Rust **direct-indexed token archive** (strictly forward/direct lookup by dialed parameters, zero inverted-index overhead).
- **Role:** Stores every token the underlying model has already generated alongside compact direct metadata (e.g., last-seen position and what role/context that token served).
- **Surgical Parameterized Handshake (Not whole-page dumps, not external JSON tool calls!):**
  1. **Dialed Request (`Model → knowledge.rs`):** Instead of requesting a bloated multi-token page, the model internally dials specific query parameters (e.g., *"When did I last generate Token 5, and what was Token 5 for?"*).
  2. **Targeted Return (`knowledge.rs → Model`):** `knowledge.rs` looks up the direct index and returns **ONLY that exact minimal record**—avoiding whole-page transfer bottlenecks.
  3. **Flush + Ack (`Model → knowledge.rs`):** The instant the model reads the targeted answer and knows what to do next, it **flushes that temporary context out of working memory** and sends an **`@OK`** acknowledgment back to `knowledge.rs`.
- **Why this unlocks "Infinite Parsing":** Working memory stays tiny and constant forever (1 active token + Scoped Attention table), while `knowledge.rs` archives an unbounded history and serves surgical, zero-bloat direct lookups on demand.

### 2.5 2D Spreadsheet / Grid Context (`grid_context.rs`)
- **Replaces flat 1D context tapes:** Instead of a dumb 1D scroll of tokens (`[t0, t1, t2, ...]`), Cosmic organizes active context as a **2D structured spreadsheet grid `(rows × cols)`** of compact cells (like Excel rows, columns, and lists).
- **How it works (Learned, NOT rule-based):**
  - **Rows** act as ordered list entries / events / active slots; **Columns** act as structured facets/attributes of each entry.
  - As each single token streams through and flushes, the learned core updates the targeted **`(row, col)` cell** directly in `O(1)` time (`grid[row][col]`).
  - Integrates seamlessly with **Scoped Attention** and **`knowledge.rs`**: instead of scanning a 1D wall of text, lookups can directly address exact 2D cell coordinates `(row, col)` in nanoseconds in pure Rust.

### 2.6 Internal `WIPE` — Native Model-Controlled Compaction (Zero Harness Crutches)
- **Kills external harness compaction:** Today's LLM agents rely on external harnesses to panic-summarize the chat when a context window fills up. Cosmic doesn't rely on any external harness—compaction is a **native internal primitive (`WIPE` / `@WIPE`)** controlled directly by the learned model.
- **How `WIPE` works:**
  1. The model inspects its active **2D Grid Context** (`grid_context.rs`) and **Scoped Attention** cache.
  2. When clutter builds up, the model triggers internal **`WIPE`**: it compacts/retains only the high-importance cells (archiving raw tokens safely into `knowledge.rs` if needed) and **wipes** low-importance noise rows clean back to zero.
  3. Zero external harness interrupts, zero sudden context-window crashes—the model garbage-collects its own working memory natively in pure Rust.

---

## 3. Core Engine & Pure-Rust Training Plan (Implemented in `v0.1` → `v0.5`)
- **`core.rs` (Learned Predictor Core):** Pure-Rust gated state-mixing residual core (zero `Q × K^T` attention, zero PyTorch) taking `(current 1 token + Scoped Attention table + optional surgical knowledge.rs answer)` to predict the next token ID & `@` meta-signals.
- **`cuda/cosmic_gpu.cu` (Native CUDA/cuBLAS FFI Engine):** Scaled `Cosmic` from pure CPU up to a live `1.024B`-parameter training run in `4.86 GB` total VRAM on a single 8 GB RTX 4060 Ti (`gpupc`), with strict zero-leakage causality QA (`past_diff == 0.00e+00`).

---

## 4. `Cosmic v0.6` — Next-Gen Architecture Plan (Zero Compromises)

**Goal:** Solve **undercooking** (making large `1B–2B` models train fast enough to actually get smart on `gpupc`'s 8 GB RTX 4060 Ti) AND shrink checkpoints dramatically — **without** adding Transformer attention layers, **without** copying rigid 1-bit/Ternary weights, and **without** fake model-growing shortcuts.

### 4.1 Core Rule: 100% Pure Cosmic
- Keep **zero `Q × K^T` self-attention**, **zero KV cache**, **zero PyTorch**, and **zero external Rust crates**.
- Keep **Scoped Attention**, **2D Grid Context**, **`knowledge.rs`**, and **Internal `WIPE`** completely intact.

### 4.2 "Active-Brain" Sparse Cosmic (Scoped Attention + Sparse MoE Experts)
- **The problem today:** In a standard dense model, every single token multiplies against **100% of the weights**. That makes a `2B` model `4×` slower per token than a `500M` model, so big models starve for tokens ("undercook") on a single consumer GPU.
- **How Cosmic v0.6 solves it (plain English):**
  - Keep Cosmic's fast `O(1)` **Scoped Attention + `knowledge.rs` + `WIPE`** memory layer exactly as-is.
  - Split each layer's big thinking block (the SwiGLU feed-forward network) into **8 small specialist "mini-brains" (Mixture of Experts / MoE)**.
  - For every token, a tiny learned router picks only the **top 2 specialists** and leaves the other 6 asleep.
- **Result:** You get a **`1.5B–2B` total brain** sitting in `gpupc`'s 8 GB VRAM, *but* every token only runs the math of a **`~300M` model** — training **`4×–5×` faster** while holding `2B` worth of real knowledge.

### 4.3 `Cosmic Optimizer v4` + **Cosmic Compression** *(formerly "Cosmic Codebook")*
- **Optimizer Rename & Upgrade:** Rename `V-Optimizer v3` → **`Cosmic Optimizer v4`** across Rust, CUDA, logs, and bump the `.ccosmic` checkpoint header from `CSM5` → `CSM6`.
- **Cosmic Compression (Our Own Alternative to 1-Bit / Ternary):**
  - **What it is (plain English):** Instead of forcing every weight into rigid `-1 / +1` (1-bit) or `-1 / 0 / +1` (Ternary), **Cosmic Compression** groups weights into **blocks of 64** and gives each block its own **tiny custom palette of values** (for example, a 4-bit palette = 16 custom numbers, or a 2-bit palette = 4 custom numbers picked specifically for those 64 weights).
  - **Everyday analogy:** It's like saving an image with a custom 16-color palette for each small tile instead of forcing the whole image into harsh black-and-white.
  - **Result:** Shrinks saved checkpoints by **`2×–5.33×`** (`350.70 MB` for our ~1B model vs `1,870 MB` BF16!) while preserving the smooth precision Cosmic's streaming memory needs. *(Renamed from "Cosmic Codebook" → **"Cosmic Compression"** in `v0.6.0` for clarity.)*

### 4.4 Pure-Speed `gpupc` Engine Overhaul (Direction 3)
Three concrete upgrades in `src/bpe.rs` and `cuda/cosmic_gpu.cu` that multiply real training speed on `gpupc`:

1. **~3×–4× Bigger BPE Vocabulary (`2,048` → `6,144` or `8,192` tokens):**
   - *Plain English:* Right now, Cosmic reads tiny ~1.7-character pieces per token. Bumping the vocabulary to ~6K–8K lets each token carry ~3–3.5 characters (whole common words/subwords), so **`gpupc` digests nearly `2×` more real English text per second** for the same amount of GPU math.
   - `knowledge.rs`'s fast GPU lookup table will be updated so it still runs in `O(1)` constant time at the larger vocab size.
2. **Cut GPU Memory Traffic in Half (`FP32` → `BF16` Internal Activations + Fused GEMMs):**
   - *Plain English:* Currently, temporary layer outputs inside `cuda/cosmic_gpu.cu` are stored as heavy 32-bit numbers (`FP32`, 4 bytes each) and repeatedly converted back and forth to 16-bit (`BF16`, 2 bytes each) before every matrix multiply.
   - Keeping layer workspace data in **16-bit (`BF16`)** cuts the data moving across `gpupc`'s `288 GB/s` memory bus **in half**, and fusing `mem_u` + `mem_g` into one combined matrix multiply eliminates wasted kernel launches.
3. **Gradient Accumulation (Explained in Plain English):**
   - *What is a gradient?* After the model reads a batch of text and checks its mistakes, the **gradient** is just the "list of nudges" telling each weight whether to move slightly up or down to make fewer mistakes next time.
   - *The problem on an 8 GB GPU:* Because VRAM is tight at `500M–2B`, we can only fit a tiny batch of text at once (`2,048` tokens). Updating the weights after every tiny batch is like **changing your entire study strategy after grading just 1 quiz question** — super noisy, lots of zig-zagging, slower learning.
   - *How Gradient Accumulation fixes it:* Instead of updating the weights right away, we run **4 or 8 tiny batches in a row** and **add their nudges (gradients) together** into one running total. Only after reading all 4 or 8 batches do we hand that clean, averaged total to **`Cosmic Optimizer v4`** to update the weights once.
   - *Why it's awesome:* You get the **smooth, rock-solid learning quality of a huge batch** (`16K–32K` tokens per update) while using the **tiny VRAM of a small batch** (`2K` tokens at a time)!

### 4.5 Non-Negotiable Verification Gate (Before Scaling to `1B–2B`)
- **Strict Causality QA:** Every new kernel (MoE router, Cosmic Codebook, larger BPE `knowledge.rs`, BF16 workspace) must pass `past_diff == 0.00e+00` (zero future-token leakage).
- **Honest `gpupc` Benchmarks:** Head-to-head comparison against `Cosmic v0.5` on the exact same `FineWeb-Edu` split measuring `val_BPC` (lower is better), `tok/s`, `chars/s`, peak VRAM, and checkpoint size on disk.
- **`v0.6` Final Status:** Frozen / Alpha-Only. `cosmic_v06_1b_omni_190m.ccosmic` (`980.63M` params, `step=3202`, `0.6979 val_BPC`, `4.78 GB` VRAM, published to `VoidOSS/Cosmic-Alpha-v0.6-1B-190-min`) is the final `v0.6` checkpoint unless Talmeez explicitly revisits it later for a formal release.

---

## 5. `Cosmic v0.7` — `4.13B` Hybrid Engine & True Long-Range Recall (Live on Single `8 GB` GPU)

`Cosmic v0.7` keeps 100% Pure Cosmic (**zero `Q × K^T` self-attention, zero KV cache, zero PyTorch**) while fixing every ceiling exposed by `v0.6` and scaling to **`4.13 Billion Parameters`** (`4,132,721,664`) on a single **`8 GB` RTX 4060 Ti** (`5.20 GB` active / `5.78 GB` peak VRAM, **`99%` GPU utilization**).

### 5.1 What "Hybrid `BF16` Shared Trunk + `Block-64 INT8-SR` Experts" Means (ONE Model, Not Two!)
- **It is ONE single neural network** — think of a **tree** (or a **highway with 24 side rooms**):
  - **The Shared Trunk (`~169M` params = `0.33 GB` in `BF16`, ~4% of the model):** The main "spine" that **every single token** passes through — reading input tokens (`tok_emb` + `emb_conv5`), normalizing (`RMSNorm`), remembering context (`ScopedAttention v2` + `knowledge.rs v2`), deciding which specialists to wake (`router`), and predicting the next token (`lm_head`). Because every token depends on these core layers, keeping them in crisp **16-bit `BF16`** protects accuracy completely (our 5-minute `50M` parity ablation proved quantizing the trunk costs `+0.35 BPC`!).
  - **The 24 Specialist Experts (`~3.96B` params = `3.81 GB` in `Block-64 INT8-SR`, ~96% of the model):** The 24 SwiGLU feed-forward specialist "rooms" (`ffn_gu` + `ffn_down` per layer, `Top-2` active per token = **`499.41M` active params/token**). Each block of 64 weights is stored as `INT8` + one `FP16` scale (`1.03125 bytes/param`), dequantized on-the-fly into a tiny `18 MB` `BF16` staging buffer right before Tensor Core math, and updated with **unbiased IEEE stochastic rounding** (`INT8-SR`) so small learning-rate steps never stall.

### 5.2 True Long-Range Memory (`ScopedAttention v2` + `knowledge.rs v2` + `<|eot|>`)
- **`ScopedAttention v2` (Fixed Forget-Rate Gate):**
  - `v0.6` multiplied `base_a * (1 - 0.35 * g)`, which accidentally crushed even the slowest 512-token memory channel down to a `3.6`-token half-life at initialization.
  - `v0.7` spans log-spaced half-lives from **`2 → 1,024` tokens** and scales only the *forget rate* `(1 - base_a)` by `[0.25× .. 2.0×]`, preserving true **`455 → 2,048`-token half-lives** on slow channels (exact analytical backward gradients, zero extra VRAM or speed cost).
- **`knowledge.rs v2` (Inverse-Linear Freshness):**
  - Replaced `v0.6`'s steep exponential cliff `exp(-age * 0.015)` (`1.1%` signal left at 300 tokens) with smooth inverse-linear decay **`1 / (1 + age * 0.0025)`** → **`57%` signal at 300 tokens (`52×` stronger recall of `<think>` hex codes, variable names, and function signatures!)**.
- **Clean `<|eot|>` End-of-Turn Handling:** Inference output is cut at `<|eot|>` instead of hallucinating a fake next `User:` turn, and (since the `75m` QA patch, §5.4) generation itself also stops there.

### 5.3 Pinned-RAM `Cosmic Optimizer v4` & `CSM7` Checkpoint Format
- All **`4.13B`** weights stay **100% resident on the GPU** (`4.14 GB` total for Hybrid `BF16` Trunk + `INT8-SR` Experts).
- **`Cosmic Optimizer v4` (`4.09 GB` at `1.06 B/param`)** lives in **Pinned System RAM (`cudaMallocHost`)** out of `16 GB` RAM (leaving `~7–8 GB` free for Windows) and streams one tensor at a time into a tiny `10 MB` GPU staging buffer during backward.
- **Verified Live on `gpupc` (`RTX 4060 Ti 8 GB`, `--preset 4b`, `24E/Top-2`, `L=20, D=1536, F_exp=1792`):**
  - **`[QA PASS]`** `past_diff = 0.00e0`, `future_diff = 4.6935`
  - **VRAM:** **`5,326 MiB` (`5.20 GB`)** active / **`5.78 GB` peak** (zero WDDM spillover!)
  - **GPU Utilization & Thermals:** **`99%` GPU utilization**, **`70.8 °C`**, **`145.35 W`**
  - **60s From-Scratch Sprint:** `1,152 tok/s` (`2,354 chars/s`), `val_BPC: 6.3360 → 4.3502`
- **Checkpoints (`CSM7`):** Magic `0x43534D37` saves the `BF16` trunk + `Block-64 INT8` experts + `Cosmic Optimizer v4` state, and seamlessly exports **4-bit (lossless, `~2.0 GB`)** or **2-bit (`~1.4 GB`)** Cosmic Compression deployment files.

### 5.4 Early-Stop `--infer` Sampling at `<|eot|>` (`src/main.rs`, `75m` QA Patch)
- **The problem:** `cosmic_gpu_sample` (`cuda/cosmic_gpu.cu`) has no state cache. Every new token re-runs a full forward pass over the last `T = 512` tokens, and the loop always ran for the full `--max-tokens`. `<|eot|>` is not a single token under `BPE-6144` (it splits into several pieces), so the CUDA loop can't see it. The Rust side only cut the decoded text at `<|eot|>` *after* all tokens were sampled. At `--max-tokens 700` on the `4.13B` model that cost **~3.5 minutes per prompt**, even when the answer finished in 50 tokens.
- **The fix (Rust only, zero CUDA changes, zero model changes):** the `--infer` path in `src/main.rs` now calls `cosmic_gpu_sample` in **32-token chunks**:
  1. Feed the last `≤ 511` tokens of the running sequence as the prompt (the sampler keeps at most `T − 1` prompt tokens, so this matches its own sliding window).
  2. Append the 32 new tokens to the running sequence.
  3. Decode only the generated part and **stop as soon as it contains `<|eot|>`**, or when `--max-tokens` is reached.
  - Each chunk gets its own deterministic seed (`200 + prompt_idx × 1000 + chunk_idx`), and sampling temperature stays at `0.25`.
- **Result (`75m` checkpoint, 7 default prompts, `--max-tokens 600`):** all 7 completions finished in **~4 minutes total** (vs. ~3.5 minutes *per prompt* before), with code samples no longer truncated mid-function.
- **Scope:** only the standalone `--infer` mode changed. The end-of-training sample block still uses the old single-call path.

---

## 6. Cosmic V2 Engine (branch `cosmic-v2`, `2026-12-04` → `2026-12-05`)

The V2 work so far changes **how fast and how small** the same model trains, not what it computes (except Cosmic Attention, §6.2, which is an opt-in new layer). Every change so far kept VRAM the same or lower (that rule was scrapped on `2026-12-05`: freed VRAM may now buy speed or a bigger model), and every one has a start-up self-test that runs before any loss number is trusted. Full numbers: `COSMIC_V2.md`; pick-up notes: `NEXT_SESSION.md`.

### 6.1 `knowledge.rs` Lookup Fix (all `v0.5`–`v0.7` CUDA checkpoints had it wrong)
- The recall bus read the memory state **at** the previous occurrence of the current token, which only knows what came *before* it, so it could never recall what *followed* it. It now reads the state **right after** that occurrence (an "induction" lookup). Needle recall through the real engine: `1.56%` (chance) → `100%`.
- Checkpoint magic records which lookup a model was trained with: `CSM*` = old lookup, `CSK*` = fixed. Old checkpoints load in old mode automatically; `--kn-upgrade` switches them.

### 6.2 Cosmic Attention (`--slots M`, Phase 0, not adopted yet)
- `M` memory slots per layer (64–128) that tokens read from and write to by content. There is still no token-to-token attention, and the cost per token stays constant.
- Phase 0 (50M A/B): ties the plain v0.7 block on loss but is `33%` slower and drops needle recall to `14.55%`, so it is parked until the slot kernel is fixed. Checkpoints `CSV2` / `CSV3`.

### 6.3 Throughput Steps (more tokens per hour, same or less VRAM)
| Step | What it does, in plain English | Flag | 4B effect |
| :---: | :--- | :--- | :--- |
| 0b | Forward matmuls now use Tensor Cores (they were stuck on the slow strict-FP32 path) | default | `+40%` tok/s |
| 1 | **Sequence packing:** several short examples share one training row, with every memory reset at each example start | `--pack` | `2.44×` real tok/s (rows went from 47% to 87% real tokens) |
| 2 | **Optimizer overlap:** the momentum copies to and from pinned RAM run in chunks on two extra streams, at the same time as the optimizer maths | default | `+11%`, bit-identical |
| 2b | **4-bit momentum:** sign + 3-bit level per value, stochastic rounding so it stays unbiased; checkpoints still store INT8 | `--opt4` | `+19%`, pinned RAM `4.19 → 2.22 GB` |
| 3 | **MoE without host syncs:** expert offsets computed on the GPU, counts copied asynchronously | default | exact, no speedup |
| 4 | **Cosmic Quantization (CQ)**, §6.4 | default (`--no-cq` off) | VRAM `5.78 → 3.94 GB`, `-11%` tok/s |

Best 4B flags: `--aligned --pack --opt4 --batch 2 --seq 1024 --accum 4` (CQ is on by default since `2026-12-05`; `--no-cq` for the old INT8-on-GPU mode).

### 6.4 Cosmic Quantization (CQ, formerly Space Quantization / `--sq`) — Weights Trained in 4 Bits
- **What changes:** without CQ, each expert weight lives on the GPU as INT8 + an FP16 scale per block of 64 (`1.03 bytes/weight`). With CQ, the GPU only holds a **4-bit code** per weight, pointing into **one learned 16-value palette per expert tensor**, times the same FP16 block scale: `0.5 + 2/64 ≈ 0.53 bytes/weight`. The weight the model actually uses is `palette[code] × block_scale`.
- **Where the precise weights go:** the INT8 "master" copy moves to pinned CPU RAM. It is only needed when the weights change, so it crosses PCIe only on the **last micro-step** of each optimizer step, through the §6.3 step-2 overlap pipeline. The optimizer kernel updates the master and writes the weight's new 4-bit code in the same pass.
- **How the palette is learned:** for each expert tensor, a histogram of its INT8 master values (only 255 possible values, so this is exact) → Lloyd-Max (1-D k-means) picks the 16 values with the lowest squared error → a 256-entry table maps every INT8 value to its nearest palette value. Palettes are re-fitted at start-up, after every checkpoint load, and every `--sq-refit N` optimizer steps (default `100`).
- **Why not the original spec:** the plan first said "a 16-value palette per block of 64" (the Cosmic Compression export format). That stores 16 BF16 values per block, which is `1.00 bytes/weight`, no smaller than INT8. Sharing one palette per tensor is what makes the halving possible.
- **Checkpoints don't change:** they save the INT8 masters (`CSK7`), so CQ and non-CQ runs can resume each other's checkpoints.
- **Default everywhere (`2026-12-05`):** CQ is on for every model unless `--no-cq`; it switches on the INT8 weight layout and the pinned-RAM optimizer itself. Dense models are covered too: their FFN is registered as a single expert (E = 1), so it trains as 4-bit codes through the same path. The trunk stays BF16. Resuming a BF16-weight checkpoint (`CSM6`/`CSK6`/`CSV2`) turns CQ off automatically.
- **Requirements:** INT8 weights + pinned-RAM optimizer (automatic with CQ). The 4B uses `3.78 GB` of pinned RAM for masters, plus `2.22 GB` of momentum with `--opt4`.
- **Self-test `COSMIC QUANTIZATION`:** GPU dequant matches a CPU reference bit for bit; every code is the nearest palette value to its master (at start-up and after a real optimizer update); relative RMSE of CQ vs master ≈ `0.09`.
- **A/B results (`2026-12-05`, equal time):** 4B from `200m` (10 min): val `0.2165` (INT8) vs `0.2187` (CQ), real tok/s `1,685` vs `1,499` (**−11%**, i.e. slower, from the master traffic), VRAM `5.78` vs **`3.94 GB`**. Converting the trained `200m` to CQ with no training costs only `+0.001` BPC. 50M MoE: val `0.1661` vs `0.1640`. A 25-minute CQ stage then ran spike-free at `3.94 GB` and took val `0.2654 -> 0.1991`.
- **Routing agreement (diagnostic, not a gate):** share of (layer, token) top-2 expert choices that match a forward pass run from the INT8 masters: `~95%` (50M), `~80%` (4B). The first plan made `>= 99%` a hard gate. Talmeez dropped it on `2026-12-05`: the model trains and runs in CQ, never from the masters, and the choices that flip are between near-tied experts (the loss doesn't move). The quality gates are val BPC vs INT8 and the benchmarks; the agreement number is still printed so a sudden collapse would stand out.

### 6.5 The 2B → 6B Ladder and the Page-Locked RAM Limit (`2026-12-05`)
- **Presets `2b`, `3b`, `4b`, `5b`, `6b`:** one shared shape (`D = 1536`, expert FFN `1792`, Top-2), size set by layer count and default expert count: `2b` = 14 layers × 16 experts (`1.97B`), `3b` = 16 × 22 (`3.05B`), `4b` = 20 × 24 (`4.13B`), `5b` = 24 × 24 (`4.96B`), `6b` = 24 × 30 (`6.14B`). Each token still only runs ~`0.36–0.60B` parameters (2 experts per layer). All default to CQ + 4-bit momentum.
- **Measured VRAM (90-second smoke tests):** `2.78 / 3.34 / 4.41 / 5.00 GB` for 2b / 3b / 5b / 6b (4b: `3.94 GB`). A 6B-parameter model trains on the 8 GB RTX 4060 Ti with ~3 GB to spare.
- **The RAM wall:** CQ keeps the precise INT8 masters in CPU RAM. Windows only lets CUDA page-lock ("pin") about half of physical RAM (~`7–7.5 GB` of gpupc's 16 GB). 6b needs `5.67 GB` masters + `3.30 GB` momentum, which is over that. Momentum is used every micro-step, so it gets the pinned budget first; the masters fall back to ordinary RAM. That's safe because masters are only read and written with host-side copies (once per optimizer step), never read by a kernel straight from host memory; the cost is less overlap on the last micro-step.
- Full tables: `COSMIC_V2.md`, "Step 4c result".

### 6.6 MoE Training Stability: Optimizer Fixes + Expert-Balance Routing (`2026-12-05`, CSM2A-1.5B)
- **Why:** the first 60-minute CSM2A-1.5B stage (L12, 14 experts Top-2) spiked twice (val `0.67 -> 2.77` and `0.57 -> 1.49`). Single A/B reruns are noisy (MoE dispatch order uses atomics, so runs aren't bit-reproducible), so the engine got a per-step diagnostic instead of guesswork.
- **`--step-stats <csv>`:** one row per optimizer step: loss, LR, largest absolute output logit and router logit (+ which layer), smallest / largest tokens any expert got in any layer, and per tensor group (embeddings, conv5, lm_head, norms, memory, `knowledge.rs`, router, expert gate/up, expert down) the largest block update relative to the LR and the largest gradient RMS. `tools/step_stats_view.py` finds spikes and prints the window around them.
- **Optimizer fix 1, starved experts:** an expert that got no tokens in a micro-step used to skip its optimizer call entirely. On the first micro-step that skips the momentum decay, on the last it skips the weight update, so a rarely used expert built up undecayed momentum. Now it takes a zero-gradient step on the first and last micro-step.
- **Optimizer fix 2, second moment:** with gradient accumulation, momentum `m` summed all micro-steps but the per-block `v` (gradient size estimate) only saw the last one. A block with gradient early in the step and almost none at the end divided a full `m` by a tiny `sqrt(v)` = a huge update. `v` is now accumulated over micro-steps exactly like `m`.
- **Router collapse:** update sizes were healthy everywhere; the router wasn't. Within ~10 steps of init one expert took ~46% of its layer's 16,384 token-expert assignments while another got zero. An Adam-style step moves every router weight by ~LR, so a router logit can move by `~D x LR = 1536 x 2.3e-4 = 0.35` per step: routing reshuffles in a few steps and sends experts tokens they never trained on.
- **Fix, expert-balance bias (selection only, DeepSeek-V3 style):** each layer keeps a bias per expert that is added to the router logits only when picking the top-2 (the mixing weights still use the plain softmax). After every micro-step `b_e += gamma/A * clip((mean - n_e) / mean, -1, 1)`, then the biases are re-centred to zero mean (`gamma = 0.01`, `--route-balance G`, `0` = off). Underused experts get picked more, overloaded ones less, without touching the language-model gradient. Plus **router LR 0.1x** (`--router-lr S`). In plain words: a small handicap per expert that only affects who gets picked.
- **Checkpoint:** the biases are stored in a trailing `RBIA` section (magic `0x41494252` + `L x E` floats) of both `.ccosmic` and `.ccosmic-cb`, so inference routes exactly as training did. Older files load with zero bias; older readers ignore the extra bytes.
- **Result:** the rerun of the same 60-min Stage 1 had zero spikes and ended at val `0.4392` vs `0.4891`, same speed and VRAM. Routing still starts collapsed (set by the random init) but is rebalanced in ~35 steps and no expert is starved after step 50.
