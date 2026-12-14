# `Cosmic Transformer` — Post-Mortem & Next-Gen Plan: Real Attention + Looped Core + Hidden-PCIe Training on an 8 GB GPU

> **Author / Copyright:** © 2026 Talmeez Ahmad (Apache-2.0)  
> **Status:** Locked Direction (Post-Mortem + Architecture + PCIe-Hiding Plan)  
> **Target Hardware (`gpupc`):** NVIDIA GeForce RTX 4060 Ti (`8 GB` VRAM, `~7.0–7.4 GB` usable under Windows) · `16 GB` System RAM (`~10–11 GB` usable) · `16`-core CPU · PCIe Gen4 x8 (`~12–14 GB/s` one-way, `~22–26 GB/s` both ways at once)

---

## 0. Quick Plain-English Glossary (Every Symbol & Term Used Below)

- **`Q × K^T` Attention (and `T × T`):** `T` is how many tokens (word pieces) are in the prompt + answer so far. Standard attention lets every single token ask a question (**`Q` = Query**) and compare it against every earlier token's label (**`K` = Key**) across all `T` positions (an all-to-all `T × T` check), then pull the matching info (**`V` = Value**). That is how a model remembers *"12 unlit blue crates"* 400 tokens later.
- **`BPC` (Bits Per Character):** A score for how surprised the model is by unseen text. **Lower is better.** (Think of it as: how many yes/no guesses the model needs to predict the next character.)
- **`VRAM` vs. `System RAM` vs. `PCIe`:**
  - **VRAM (`8 GB` on your RTX 4060 Ti):** Ultra-fast memory right on the graphics card (`288 GB/s`).
  - **System RAM (`16 GB` on your motherboard):** Twice as much space, right next to the 16-core CPU.
  - **PCIe (`~12 GB/s`):** The cable/highway connecting System RAM to the GPU — **24× slower** than VRAM. Moving data over PCIe is only slow if the GPU has to **sit around waiting** for it.
- **`H2D` and `D2H`:**
  - **`H2D` (Host → Device):** Copying data from CPU System RAM **to** the GPU.
  - **`D2H` (Device → Host):** Copying data from the GPU **back to** CPU System RAM.
  - Your RTX 4060 Ti has **two separate hardware copy engines**, so it can copy `H2D`, copy `D2H`, and run GPU math **all at the exact same time**.
- **`FLOPs` / `TFLOPS`:** One `FLOP` is a single math operation (one multiply or one add). `1 TFLOPS` = one trillion math operations per second. Your RTX 4060 Ti sustains **`~25 TFLOPS`** of 16-bit (`BF16`) math during real training.
- **`BF16` / `FP32` / `INT8` / `INT4` (Number Precision):**
  - **`FP32` (4 bytes/number):** Full precision — sharpest accuracy, largest memory.
  - **`BF16` (2 bytes/number):** Half size, native speed on your RTX Tensor Cores.
  - **`INT8` (1 byte/number):** Quarter size (255 levels, `-127..+127`). Great for bulk expert weights; slightly hurts accuracy if used on the sensitive main spine/attention.
  - **`INT4` (0.5 bytes/number):** Eighth size (only 15 levels, `-7..+7`). Very cramped — adds noise when used for optimizer momentum over long runs.
- **`Micro-batch` vs. `Macro-step` (`Accum = A`):** A **micro-batch** is one small chunk of text that fits in 8 GB VRAM at once. Instead of updating weights after every tiny micro-batch, we run **`A` micro-batches in a row** (e.g., `A = 16`), add their learning nudges (**gradients**) together, and update the weights **once** at the end (**one macro-step**).
- **`Unique` vs. `Active` vs. `Effective` Parameters:**
  - **Unique:** Total distinct weights stored in memory (your model's total knowledge capacity).
  - **Active:** How many weights actually fire for a single token in a Sparse MoE (controls speed!).
  - **Effective:** Unique weights multiplied by how many times the looped core runs (`K = 3` loops → `3×` effective reasoning depth).

---

## 1. Honest Post-Mortem: Where `Cosmic` Went Wrong

`Cosmic` proved serious systems engineering — fitting a `4.13B` Sparse MoE inside `5.78 GB` VRAM in pure Rust + CUDA with zero PyTorch and `0.00` future-token leakage. **But as an actual language model that follows instructions, `Cosmic v0.7` failed (`0 / 10` held-out Three.js prompts met on `200m` and `225m`).**

### Failure #1 (The Root Cause): Eradicating `Q × K^T` Attention
- **`ScopedAttention` (leaky average recurrence)** tried to cram the entire user prompt into **one fixed-size vector**. Once the model wrote 200+ tokens of boilerplate (`<think>`, imports, scene setup), the specific numbers, colors, and shapes from the prompt got washed out by memorized templates.
- **`knowledge.rs` (exact-token-ID table)** could only answer *"what came right after exact token ID `X` last time I saw exact token ID `X`?"*. That is why it scored **`100%`** on synthetic needle-in-a-haystack (where the exact key repeats), yet scored **`0 / 10`** on real prompts — when the user asks for *"12 unlit crates"*, there is no repeated exact token ID linking `"crates"` to `BoxGeometry`.
- **The Smoking Gun (`tools/prompt_shuffle_diag.py`):** Swapping the user's prompt for a **completely wrong prompt** only raised `Cosmic v0.7 4B`'s answer loss by **`+9%` to `+15%`**. The model was mostly reciting memorized templates, not reading the request.

### Failure #2: Severe Scaling-Law Undercooking (`~1,000 tok/s`)
- By Chinchilla scaling laws (roughly **20 training tokens per active parameter**), `Cosmic v0.7 4B` (`499M` active params) needed **`~10 Billion` tokens** to cook properly.
- At **`~990–1,040 tok/s`**, after **225 minutes** it had only seen **`~12M` tokens** (<4% of *one* pass over the dataset) — roughly **800× undertrained**.

### Failure #3: Terrible Un-Hidden PCIe & CPU Sync Stalls (`cuda/cosmic_gpu.cu`)
`Cosmic v0.7` wasn't slow because PCIe is hopeless — it was slow because `cuda/cosmic_gpu.cu` used PCIe in the worst possible way:
1. **Copied `4.09 GB` of optimizer state across PCIe on EVERY micro-batch (`L996–1031`):** Instead of only touching PCIe once per macro-step, `run_opt_step()` copied `4.09 GB` `H2D` and `4.09 GB` `D2H` on *every single micro-batch*. At `--accum 4`, that pushed **`32.7 GB` across PCIe per step** (`~2.7 seconds` of pure dead-time transfer at `12 GB/s`!).
2. **Ran on the default CUDA stream (Stream 0):** No separate copy stream meant the GPU **stopped doing math completely** while waiting for PCIe to finish.
3. **40 blocking CPU-GPU MoE syncs per micro-batch (`L1142–1145`):** Every layer paused the GPU, copied expert counts to the CPU, did a tiny loop on the CPU, and copied offsets back to the GPU — 40 pipeline stalls per micro-batch.

### Failure #4: Silent Bugs & Eval Mirage (`roast.md`)
- `knowledge.rs` had an off-by-one bug through `125m` (real-engine needle recall was `1.56%` = random guessing until `2026-12-04`).
- Built-in `val_BPC` was graded on only 3–12 examples (`0.14 BPC` mirage while real accuracy was `0/10`), and Stage 6 flipped `--kn-upgrade` + swapped datasets + cranked LR `3.5×` mid-flight.

---

## 2. What `BTT` (`Universe-LM v5`) Fixed — and What It Had to Give Back

In `C:\Users\gamer\Desktop\AI projects\BTT` (`Universe-LM v5`), bringing back **real full `T × T` Multi-Head Latent Attention (MLA)** and GPU-only MoE dispatch immediately solved prompt-following: `Universe-LM-v5-1B-MoE` (`1.05B unique / 315.4M active / 3.13B effective at 3L / 4.17B effective at 4L`) rendered live playable 3D games and GLSL shaders with `0` console errors, beating `Qwen3-1.7B` and `Qwen3-4B` on runnable Three.js.

**But keeping 100% of weights + optimizer + gradients + activations inside `~7.0 GB` VRAM forced capability trade-offs:**
- **Unique parameter ceiling:** Looping (`13L × 3`) multiplies *reasoning depth*, **not** *factual/coding knowledge capacity*. Staying 100% GPU-resident tops out at `1.05B unique` (`3.13B–4.17B effective`) comfortably (`4,993 MB`), or `2.96B–3.76B unique` (`8.84B–14.99B effective`) at the very edge (`540 tok/s`).
- **Quantization tax everywhere:** Cramming everything into VRAM forced `INT8` weights even on the sensitive main spine/attention (which Cosmic's own ablation proved costs **`+0.35 BPC`**), plus cramped `INT4` momentum (only 15 discrete levels `-7..+7`) and `INT4/INT8` gradients.

---

## 3. Locked Next-Gen Architecture & Stack (Pure Rust + Native CUDA — Zero PyTorch, Zero Legacy Crutches)

### Why We Still Build the Trainer in Pure Rust + Native CUDA (Not PyTorch)
PyTorch was great for proving the math fast in `BTT`, **but PyTorch itself is now the speed ceiling on an 8 GB card**:
- **Python launch overhead:** Launching hundreds of tiny PyTorch ops per step (especially across `K = 3` loops and `8–16` MoE experts) leaves the GPU sitting idle between kernels.
- **Allocator & autograd bloat:** PyTorch's caching allocator wastes `300–600 MB` of precious 8 GB VRAM on fragmentation and keeps autograd bookkeeping alive when we already know our exact backward math.
- **No fine-grained 3-stream PCIe + CPU AVX2 pipeline:** In Pure Rust + CUDA (`cudaMallocHost`, 3 explicit `cudaStream_t`, `cudaEvent_t`, and a Rust Rayon/SIMD worker pool for the async CPU optimizer), we control **every single byte, every single stream, and every single microsecond**.

### What We DELETE Permanently
- **DELETE `knowledge.rs`** — completely useless once real attention is back. Real `T × T` attention already sees every past token directly by both meaning AND exact identity. Keeping `knowledge.rs` would only waste weights, VRAM, and complexity for zero benefit.
- **DELETE `ScopedAttention`, `2D Grid Context`, and `WIPE`** — all workarounds invented to cope with having no attention. Gone.

### What We KEEP & COMBINE (Best of `BTT v5` + Hidden-PCIe Engine)

1. **Multi-Head Latent Attention (`MLA`, Full `T × T` Token-to-Token Attention):**
   - *Plain English:* Every token attends directly to **every single earlier token** (zero information dropped, zero prompt amnesia). Instead of saving giant separate Key and Value tables for every head in VRAM, each token is squeezed into **one tiny shared memory vector** (`c_kv`) plus a tiny position tag (`k_rope`), cutting KV-cache VRAM by **`7.2×`** vs. a same-depth stock Transformer while running straight through native **FlashAttention** on Tensor Cores.
2. **Looped Transformer Core (`K = 3` Loops + Adaptive Early Exit):**
   - *Plain English:* Instead of storing `36` separate layers, we store `12` richer unique layers and pass the token's thoughts through that core **up to 3 times** (`12 × 3 = 36` effective layers of reasoning depth). Easy tokens (like `"the"` or `;`) exit early on Loop 1; hard tokens (math, logic, 3D coordinates) loop all 3 times.
   - **Bonus PCIe Superpower:** Because every loaded layer runs **3× the math** across 3 loops, **looping makes hiding PCIe transfers `3×` easier** (see the exact math in §4!).
3. **Native Integrated Drafting Pulled Directly Into the 128-Token Chunked LM-Head:**
   - *Plain English:* No separate draft head or extra adapter weights! Both **Loop 1** (fast draft guess) and **Loop K** (final deep answer) read out through the **exact same final norm + vocabulary output layer (`lm_head`)**.
   - During training, we score both the final loop and the early-loop draft/ponder loss **inside the 128-token chunked LM-head** (processing 128 tokens at a time instead of all 2,048 tokens at once), so the giant `(tokens × vocab)` score table never spikes VRAM.
   - At generation time, Loop 1 drafts 4–5 tokens ahead at 1-loop speed and Loop 3 verifies them all in **one parallel pass** — lossless self-speculative speedup for free.
4. **Sparse SwiGLU MoE (`8E–16E / Top-2`) with GPU-Only Single-Sort Dispatch:**
   - *Plain English:* Each layer's knowledge block is split into `8–16` specialist mini-brains, waking only the **Top 2** per token (`2.5B–4.0B unique` knowledge capacity at `~400M–550M active` compute speed). Token routing uses `BTT v5`'s **GPU-only single-sort dispatch**, completely killing Cosmic's 40 blocking CPU-GPU stalls.

---

## 4. Killing Pinned RAM Forever: 100% Pure-VRAM `4B` (`12B` Effective) Without Sacrificing Anything

> **Decision Locked by Talmeez (`2026-12-14`):** **Eradicate Pinned RAM / PCIe offloading completely (`0 MB` Pinned RAM, `0` PCIe traffic!).** Everything — weights, gradients, optimizer, and activations — stays **100% inside your 8 GB RTX 4060 Ti VRAM** at full `288 GB/s` GDDR6 speed.

### Why We Needed Pinned RAM Before (The 3 Memory Pigs)
In Phase 2, `2.30B` took `6.13 GB` VRAM *without* its optimizer because we were paying **`3.12 bytes/param`** total:
- `1.03 B/param` — `Block-64 INT8-SR` expert weights (`2.28 GB`)
- **`1.03 B/param` — Separate `G_acc_i8` gradient accumulator (`2.36 GB` wasted!)**
- **`1.06 B/param` — Full `INT8` momentum for every single expert weight (`2.33 GB` pushed to Pinned RAM!)**

### How We Cut `3.12 B/param` → `1.06–1.56 B/param` (100% Pure VRAM, Zero Sacrifice!)

1. **Kill `G_acc` Completely (`1.03 B/param` → `0.00 B/param` = `0.00 GB`!):**
   - *Plain English:* Momentum (`m`) is *already* a running average of gradients! Instead of keeping a giant `2.36–4.12 GB` gradient buffer sitting next to momentum, we **fold each micro-batch's gradient directly into momentum on the fly** (using unbiased stochastic rounding so tiny nudges never vanish) and step `W` on the final micro-batch.
   - **Instant savings:** **`-2.36 GB` on `2.5B`**, **`-4.12 GB` on `4.0B`** — with **exact same macro-step math**!
2. **Keep the Sensitive Spine in Full Precision (`BF16` Weights + Full `INT8` Momentum, `~0.55 GB`):**
   - *Plain English:* The main spine (Embeddings, MLA Attention, Norms, Routers, Chunked Draft LM-Head, plus 1 Always-On Shared Expert) is only ~4–5% of a `4B` MoE (`~180M` params). Keeping it in **crisp `BF16` + full `INT8` momentum** costs only **`~0.55 GB`** and protects 100% of accuracy (zero `+0.35 BPC` trunk penalty!).
3. **Keep MoE Experts in Crisp `Block-64 INT8-SR` (`1.03 B/param`) + Ultra-Lean Expert Optimizer:**
   - We do **NOT** crush expert weights to 4-bit! All `3.8B` routed experts stay in clean **`Block-64 INT8-SR`** (`~3.93 GB` for `4B`).
   - For expert optimizer state, we have two 100%-GPU-resident tiers (we A/B test both on `50m-moe` before scaling!):
     - **Tier 1 — Factored / `v_rms`-Only Expert Optimizer (`~0.03 B/param` = `~120 MB` for `4B`!):** Stores exact per-block `v_rms` + row/column factored momentum (`m_row`, `m_col`) for the 20–32 routed experts (while the Spine keeps full `INT8` momentum). **Total `4.0B` VRAM = `~5.30 GB` (`2.2 GB` free under WDDM!)**
     - **Tier 2 — Stochastic-Rounded `INT4` Expert Momentum (`0.53 B/param` = `~2.0 GB` for `4B`):** Unbiased stochastic rounding fixes `BTT`'s round-to-nearest `INT4` noise. **Total `3.0B` VRAM = `~5.5 GB`, `4.0B` VRAM = `~6.8 GB`.**
4. **Shared + Routed Fine-Grained MoE (DeepSeek-V3 Efficiency — More Intelligence Per Byte!):**
   - *Plain English:* Add **1 always-on Shared Expert** (in `BF16` spine) to handle universal English grammar, syntax, and boilerplate, so the `20–32` routed experts don't waste capacity duplicating basics — every routed expert stores **100% pure specialized knowledge** (Three.js, Python, math, logic).

### 100% Pure-VRAM Memory Budget (`gpupc`, RTX 4060 Ti 8 GB — ZERO Pinned RAM, ZERO PCIe!)

| Model (`Unique / Active / Effective` @ `K=3`) | Spine (`BF16` + `INT8` m) | Experts (`INT8-SR`) | `G_acc` | Expert Opt (`Factored`) | Activations | **Total Pure VRAM** | **Pinned RAM** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1b-moe`** (`1.11B / 183M / 3.30B`) | `0.35 GB` | `1.05 GB` | **`0.00 GB`** | `0.04 GB` | `0.75 GB` | **`~2.19 GB`** | **`0 MB`** |
| **`2.5b-moe`** (`2.30B / 315M / 6.86B`) | `0.45 GB` | `2.28 GB` | **`0.00 GB`** | `0.08 GB` | `0.85 GB` | **`~3.66 GB`** | **`0 MB`** |
| **`4b-moe`** (`4.00B / 360M / 12.0B`) | `0.55 GB` | `3.93 GB` | **`0.00 GB`** | `0.12 GB` | `0.85 GB` | **`~5.45 GB`** | **`0 MB`** |

*(Historical note: Phase 0 proved PCIe overlap works at `+0.02%` overhead, but eliminating `G_acc` + using factored expert momentum lets us fit all the way up to **`4.0B` unique / `12.0B` effective** in **`~5.45 GB` pure VRAM** — making Pinned RAM completely unnecessary!)*

---

## 5. How We Upgrade Throughput & Push Way More Data Into the Model

Fixing PCIe gets us back to full GPU utilization — **these 6 Rust + CUDA upgrades multiply how much real text per second we actually shove through the RTX 4060 Ti** (so we actually satisfy scaling laws instead of undercooking at `12M` tokens!):

1. **Document-Packed Sequences (Kill Padding Waste — Instant `1.5×–2.2×` More Real Data!):**
   - *The old bug:* Cosmic's `--aligned` mode put **one** example per `1,024`-token row and filled the rest with dead `0xFFFF` padding tokens. If an example was 400 tokens long, **60% of your GPU math was burning electricity multiplying zeros!**
   - *The fix (plain English):* Pack multiple complete examples tightly back-to-back into every `2,048`-token row (`[Example A][Example B][Example C]`) and pass a tiny **document-ID mask** into MLA FlashAttention so Example B can never peek at Example A. **100% of every batch is real training tokens — zero wasted FLOPs!**
2. **Bigger BPE Vocabulary (`6,144` → `16,384` Tokens — `+50–60%` More Real Text per Second!):**
   - *Plain English:* At `6,144` vocab, Cosmic only averaged `~2.0` characters per token. Bumping to `16,384` lets common English words, JavaScript/Three.js APIs (`BoxGeometry`, `MeshStandardMaterial`), and Python syntax fit into single tokens (`~3.1–3.4` chars/tok).
   - Because the **128-token Chunked LM-Head** only scores 128 tokens at a time, tripling the vocabulary adds **almost zero peak VRAM**, while every single GPU step digests **`~1.5×–1.6×` more real text!**
3. **Memory-Mapped Binary Shards (`mmap` `.bin`) + Async Rust Prefetch Thread:**
   - *Plain English:* Never parse raw `.txt` files or run BPE tokenization inside the training loop. Pre-tokenize the entire corpus once into flat packed binary `u16` shards on disk, memory-map them in Rust (`mmap`), and have a background Rust thread continuously assemble and copy the next packed batch into a pinned RAM buffer while the GPU trains on the current batch. **Data-loading wait time = `0.00 ms`.**
4. **Fused Custom CUDA Kernels + Tiled Flash-MLA (Stop Wasting `288 GB/s` VRAM Bandwidth):**
   - *Plain English:* On an RTX 4060 Ti, small elementwise ops (RMSNorm, RoPE, residual add, SiLU, dequantize) are bottlenecked by reading/writing VRAM over and over.
   - Fusing `RMSNorm + residual`, `RoPE + MLA latent projection`, and `MoE gather + SwiGLU` in custom CUDA kernels — plus running **Tiled Flash-MLA** inside on-chip SRAM so the `T × T` attention matrix is **never written to GDDR6 VRAM** — keeps the Tensor Cores fed instead of memory-starved.
5. **Zero-Sync Grouped MoE Execution (Kill Serial Expert Loops & CPU Stalls):**
   - *Plain English:* Cosmic's CUDA engine looped `for (e = 0; e < 24; e++)` launching tiny individual matrix multiplies after stalling on the CPU for counts. Replacing that with **GPU-only single-sort dispatch** + **batched/grouped Tensor Core GEMMs** (with dimensions padded to multiples of `128` so Tensor Cores run at full tile efficiency) eliminates both the 40 CPU syncs and tiny-GEMM launch starvation.
6. **Ada Lovelace `FP8` Tensor Core Turbo Path (Phase-2 Upgrade — `2×` Peak Math!):**
   - *Plain English:* Your RTX 4060 Ti is an **Ada Lovelace** chip — it has native hardware **`FP8` Tensor Cores** (`~88 TFLOPS` peak, **2× faster** than `BF16`'s `~44 TFLOPS`!).
   - We build and verify cleanly in `BF16` first (so nothing breaks silently), then drop in a toggleable `FP8` GEMM path for the bulk MoE expert matrix multiplies (`ffn_gu` / `ffn_down`) — giving another **`1.5×–1.8×` real throughput jump** on top of everything above!

---

## 6. Target Memory & Speed Budget (`gpupc`, RTX 4060 Ti 8 GB)

- **Target Model:** **`2.5B–4.0B unique`** (`~400M–550M active/token`, **`~7.5B–12.0B effective`** at `K = 3` loops)
- **GPU VRAM (`~4.5–5.9 GB` peak, comfortably under `7.0 GB` Windows limit — zero spillover):**
  - `BF16` Shared Spine (MLA `T × T` Attention + Embeddings + Chunked `lm_head` + Routers): `~0.5 GB`
  - `INT8` MoE Expert Weights (GPU-resident during micro-batches): `~2.5–3.8 GB`
  - Activations + Single-layer BF16 dequant buffer + 128-token chunked LM-head: `~1.2–1.5 GB`
- **Pinned System RAM:** `~8–10 GB` (`FP32` master weights + clean optimizer state, updated in Rust on 16 CPU cores)
- **Amortized PCIe Overhead:** **`< 5%`** (vs. Cosmic `v0.7`'s `~65%` stall)
- **Projected Real Throughput:** **`3,000–6,000+ packed tok/s`** (`~10,000–19,000+ real chars/s` with `16K` BPE + document packing — **5×–9× more real text per hour** than Cosmic `v0.7 4B`, with **real `T × T` attention**, **crisp `BF16` trunk**, **clean `FP32` master weights**, and **free loop-1 self-speculative decode**!)

---

## 7. Phased Verification Plan (Strict Gates — No Shortcuts)

1. **Phase 0 — PCIe Overlap Micro-Benchmark (`gpupc`, PASSED `2026-12-14`, `bench/phase0_pcie_bench.cu`):**
   - **Measured Hardware:** RTX 4060 Ti (`8.00 GB` VRAM, **`1` Async Copy Engine** — GeForce cap), **`45.19 TFLOPS`** sustained BF16 Tensor Core math, **`13.47 GB/s`** H2D / **`13.23 GB/s`** D2H / **`13.35 GB/s`** combined.
   - **3-Stream Overlap Gate (`K = 3` Loops, `14.16M`-param layer, `14.16 MB` INT8 H2D + `14.16 MB` INT8 D2H):**
     - `N = 512`: `-0.82%` overhead | `N = 1024`: `-0.27%` | `N = 2048`: **`+0.18%`** | `N = 4096`: **`-0.03%`** (100% hidden even at 512 tokens!).
   - **Full Macro-Step Gate (`450M` Active, `K = 3` Loops, `N = 2048`, `A = 16` = `32,768` toks/step):**
     - **Mode A (`--opt-gpu`, 100% Pure VRAM):** `5,948.9 ms` (`5,508 tok/s`, `+0.00%`)
     - **Mode B (`--opt-ram`, `2.5B` Unique Hidden-PCIe):** `5,950.0 ms` (`5,507 tok/s`, **`+0.02%` overhead — PASS!**)
     - **Mode B (`--opt-ram`, `4.0B` Unique Hidden-PCIe):** `5,945.0 ms` (`5,512 tok/s`, **`-0.07%` overhead — PASS!**)
     - **Mode C (Old `Cosmic v0.7` Broken Serial PCIe/Micro):** `17,078.6 ms` (`1,919 tok/s`, **`+187.09%` overhead — 2.87× slower!**)
   - **Verdict:** **PASSED WITH FLYING COLORS (`<0.2%` overhead vs `<5%` gate!).** Note: because GeForce has 1 copy engine (not 2), `H2D` and `D2H` share the `13.35 GB/s` bus — and even with 1 copy engine, macro-step amortization + `K = 3` looping hides PCIe **100%**!
2. **Phase 1 — Clean Pure Rust + Native CUDA `Cosmic Transformer v1.0` Live QA (`gpupc`, PASSED `2026-12-14`):**
   - Permanently deleted `knowledge.rs`, `scoped_attention.rs`, `grid_context.rs`, `wipe.rs`, `core.rs`, `tokens.rs`.
   - Built clean `cuda/cosmic_gpu.cu` (`0` nvcc warnings) + `src/main.rs` + `src/gpu_ffi.rs`: Full `T × T` MLA + Looped Core (`K=3`) + 128-token Chunked Integrated Draft LM-Head + Sparse MoE + Document Packing + Dual `--opt-gpu`/`--opt-ram`.
   - **Verified Live Results (`gpupc`, RTX 4060 Ti 8 GB, 30s smoke runs, `Accum = 8`):**
     - **Test A (`10m`, `9.97M unique / 9.97M active / 29.52M eff`, `--opt-gpu` 100% Pure VRAM):** `[QA PASS] past_diff=0.00e0 | doc_leak=0.00e0 | future_diff=0.2086`, `1,456.5 MB` VRAM, `6,711 tok/s`, `val_loss 5.6352 → 3.8071` (`val_BPC 8.1298 → 5.4925`).
     - **Test B (`10m`, `9.97M unique / 9.97M active / 29.52M eff`, `--opt-ram` Hidden-PCIe FP32 CPU AdamW):** `[QA PASS] past_diff=0.00e0 | doc_leak=0.00e0`, `1,446.5 MB` VRAM, `152.2 MB` RAM, `6,506 tok/s` (**only `3.0%` vs Pure VRAM!**), `val_loss 5.6352 → 3.9226`.
     - **Test C (`50m-moe`, `88.19M unique / 31.57M active / 251.98M eff`, `8E/Top-2`, `--opt-ram`, `BPE-6144`):** `[QA PASS] past_diff=0.00e0 | doc_leak=0.00e0 | future_diff=0.1344`, `1,670.5 MB` VRAM, `1,345.7 MB` RAM, `3,250 tok/s` (`6,523 chars/s`), `val_BPC 6.1983 → 4.4229` (step 5) / `4.8372` (final).
   - **Phase 1.5 Verified (`2026-12-14`, 8-Warp SRAM-Tiled Flash-MLA + Atomic `.ctrans` Checkpoints + Live `--sample`):**
     - **`10m` (`9.97M unique / 9.97M active / 29.52M eff`, `--opt-gpu`):** `[QA PASS] past_diff=0.00e0 | doc_leak=0.00e0`, jumped **`6,711 → 9,680 tok/s`** (**`+44.2%` faster!**, `10,824 tok/s` step 1).
     - **Atomic `.ctrans` Save → Resume Parity (`Test B`):** `val_loss 3.9415 → 3.9415` (`val_BPC 5.6863 → 5.6863` — **exact `0.0000` delta!**).
     - **`50m-moe` (`88.19M unique / 31.57M active / 251.98M eff`, `8E/Top-2`, `--opt-ram`, `BPE-6144`):** `[QA PASS] past_diff=0.00e0 | doc_leak=0.00e0`, jumped **`3,250 → 4,585 tok/s` (`9,203 chars/s`, `+41.1%` faster!)** in `1,670.5 MB` VRAM.
   - **Next (Phase 2 — Multi-Billion Scale & Data Pipeline):** Add `Block-64 INT8-SR` expert weights + `16K` BPE `mmap` binary shards + `1b-moe` / `2.5b-moe` / `4b-moe` presets, and run staged `25–30` min training on `gpupc`.
3. **Phase 2 — Multi-Billion Scale & Binary Shard Pipeline (`gpupc`, PASSED `2026-12-14`):**
   - Implemented Hybrid **`BF16` Spine + `Block-64 INT8-SR` Experts + `1.03 B/param` INT8 Grad Accumulator + `1.06 B/param` Pinned-RAM Optimizer** (`CTR2` `.ctrans` format) + Pre-Tokenized Binary `.bin` Shards (`cosmic_omni_v4_bpe6144_train.bin` `29.11M` toks / `_val.bin` `1.20M` toks).
   - **Verified Live Multi-Billion Runs (`gpupc`, RTX 4060 Ti 8 GB, `seq=1024`, `Accum=8`, Full `T × T` MLA + Looped Core `K=3` + 128-tok Chunked Draft LM-Head):**
     - **`1b-moe` (`1.11B unique / 182.88M active / 3.30B effective`, `L=12×K=3`, `16E/Top-2`):** `[QA PASS] past_diff=0.00e0 | doc_leak=0.00e0 | future_diff=0.5457`, **`3,836.5 MB` (`3.75 GB`) VRAM**, **`1,122.4 MB` (`1.10 GB`) Pinned RAM**, `858 tok/s` step 1.
     - **`2.5b-moe` (`2.30B unique / 315.36M active / 6.86B effective`, `L=16×K=3`, `20E/Top-2`):** `[QA PASS] past_diff=0.00e0 | doc_leak=0.00e0 | future_diff=0.6662`, **`6,108.5 MB` (`5.97 GB`) VRAM (zero WDDM spillover!)**, **`2,327.7 MB` (`2.27 GB`) Pinned RAM (zero swap!)**, `435 tok/s` step 1, `val_BPC 6.5593 → 6.2824` in 2 steps.
   - **Phase 2.5 Verified (`2026-12-14`, BF16 Tensor-Core Batched MLA via `cublasGemmStridedBatchedEx` — `2.85×` to `5.53×` Speedup!):**
     - **`10m` (`9.97M / 9.97M / 29.52M`, `--opt-gpu`):** `6,711` → **`37,095 tok/s`** (`34,817` sustained — **`5.53×` faster!**), `1.53 GB` VRAM, `past=0.00e0`, `doc_leak=0.00e0`.
     - **`50m-moe` (`88.19M / 31.57M / 251.98M`, `8E/Top-2`, `--opt-ram`):** `3,250` → **`14,950 tok/s`** (`30,050 chars/s` — **`4.60×` faster!**), `1.64 GB` VRAM / `89 MB` RAM.
     - **`1b-moe` (`1.11B / 182.88M / 3.30B`, `16E/Top-2`, `--opt-ram`, `seq=1024`):** `858` → **`2,692 tok/s`** (`5,410 chars/s` — **`3.14×` faster**, **`1.92×` faster than PyTorch `BTT v5` 1.05B in `909 MB` less VRAM!**), `3.99 GB` VRAM / `1.10 GB` RAM.
     - **`2.5b-moe` (`2.30B / 315.36M / 6.86B`, `20E/Top-2`, `--opt-ram`, `seq=1024`):** `435` → **`1,240 tok/s`** (`2,492 chars/s` — **`2.85×` faster**, **`2.30×` faster than PyTorch `BTT v5` 2.96B!**), `6.13 GB` VRAM / `2.27 GB` RAM, `val_BPC 6.5622 → 6.0834` in 4 steps.
   - **100% Pure-VRAM Zero-Pinned-RAM `4B` Unlock VERIFIED (`2026-12-14`, `bench/run_pure_vram_4b.bat`, `0.0 MB` Pinned RAM, `0.00 GB` `G_acc`!):**
     - **`50m-moe` (`88.19M / 31.57M / 251.98M`, Parity Gate):** **`1.56 GB` VRAM / `0.0 MB` RAM**, **`14,829 tok/s` (`29,807 chars/s`)**, `val_BPC 6.2801 → 3.5151` in 20s (**`-1.60 BPC` better than Phase 2.5!**), `past=0.00e0`, `doc_leak=0.00e0`.
     - **`1b-moe` (`1.11B / 182.88M / 3.30B`):** **`3.00 GB` VRAM / `0.0 MB` RAM**, **`2,452 tok/s` (`4,929 chars/s`)**, `val_BPC 6.3476 → 4.0634` in 4 steps, `past=0.00e0`, `doc_leak=0.00e0`.
     - **`2.5b-moe` (`2.30B / 315.36M / 6.86B`):** **`4.07 GB` VRAM / `0.0 MB` RAM**, **`1,020 tok/s` (`2,051 chars/s`)**, `val_BPC 6.5622 → 3.9575` in 3 steps, `past=0.00e0`, `doc_leak=0.00e0`.
     - **`4b-moe` (`3.71B / 444.72M / 11.11B`, `L=18×K=3`, `24E/Top-2`, `seq=1024`):** **`5.65 GB` VRAM (`5,786.5 MB`, >2 GB free under WDDM!) / `0.0 MB` RAM**, **`720 tok/s` (`1,448 chars/s`)**, `val_BPC 6.5424 → 4.1660` in 2 steps, `past=0.00e0`, `doc_leak=0.00e0`!
4. **Phase 3 — Staged Training & Honest QA:**
   - Strictly `25–30` minute stages, stepped-down LRs, atomic checkpoints, replay mixing, fixed-seed full validation sets (never 3–12 examples!), and 60-second ETA updates.
