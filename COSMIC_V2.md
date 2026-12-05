# Cosmic V2 — Design Plan (working name)

Copyright (c) 2026 Talmeez Ahmad (Apache-2.0). Branch: `cosmic-v2`. Status: **Phase 0 done (not passed); Cosmic Attention and the Attention Storage Bus are paused (Talmeez, 2026-12-05: the memory path performed worse, so it is on hold for now; we will come back to it). Throughput plan done through step 4c.**

## Why V2

Cosmic v0.7 (4.13B) learned the answer *format* but not to *read the request*. The prompt-shuffle diagnostic
(`tools/prompt_shuffle_diag.py`) makes this measurable: giving the 200m checkpoint the wrong prompt raises its
answer loss by only **+9%** on checklists that are a literal copy of the request (`125m`: +0.2%).

Two causes:

1. **No way to look things up.** Scoped Attention is a decaying running average: the prompt gets blurred into
   one state vector, and nothing can pull "colour = lavender, count = 12" back out sharply while writing code.
   `knowledge.rs` only helps when the exact same token repeats.
2. **Undertraining.** The 4B runs at ~1,000 tok/s (~3.6M tokens/hour); it has seen ~12M tokens.

V2 fixes (1) in the architecture and (2) by sizing the model to what this GPU can train in hours, not days.

## Ground rules

- **Zero token-to-token attention stays.** No token ever compares itself against other tokens (no `T × T`
  table). Tokens only talk to a small fixed-size memory, so cost per token stays constant at any context length.
- **No multi-day runs.** A training session is a few hours at most, in 25–30 minute stages with atomic
  checkpoints, as today.
- **Causality QA** (`past_diff == 0`) and honest baselines as for every Cosmic version.

## 1. Cosmic Attention (replaces Scoped Attention's role as the long-range path) — paused 2026-12-05

> **Paused (2026-12-05, Talmeez):** Phase 0 showed the memory slots performing worse (slower, needle recall
> `100% -> 14.55%`), so Cosmic Attention and the bus in section 2 are on hold for now; we will come back to them. The code stays in the
> engine behind `--slots M` (off by default); the Phase 0 checkpoints were deleted from gpupc.


Each layer keeps **M memory slots** (M = 64 or 128): a list of vectors, each with a key part and a value part
(slot width ~128). The slots are carried along the sequence like the recurrent state, so the layer is causal by
construction.

For every token, in order:

- **Read:** the token makes a query, scores it against the **M slot keys** (never against other tokens),
  softmaxes over the M slots, and takes the weighted mix of slot values. That mix is gated into the token's
  hidden state.
- **Write:** the token proposes a new key/value and a write strength. It picks where to write by a learned
  address over the M slots plus a "least recently used" bias, so new facts go to stale slots instead of
  overwriting fresh ones. The chosen slots blend toward the new key/value by the write strength.

Plain English: the model gets a notepad with 64–128 lines per layer. While reading the prompt it learns to jot
down what matters ("lavender", "12", "cone", "WASD"); while writing code it looks those lines up by content.

**Cost:** reading and writing touch M slots, so per token it is `M × slot_width` work (~16K multiply-adds per
layer at M = 128), the same order as the existing recurrence. Context length does not change it.

**Kept from v0.7:** the fast Scoped Attention channels for local, short-range flow (ablation decides if they
stay), the 2D grid, `knowledge.rs` induction bus, and WIPE.

**Engineering risk (honest):** backprop needs the slot contents at every step. Storing them for every token is
`M × width` floats per token per layer (~1.3 GB per 1,024-token sequence at 20 layers in FP32), too much. The fix
is the same trick Cosmic already uses for WIPE backward: keep slot snapshots every chunk (e.g. 64 tokens) and
replay the forward exactly inside the backward kernel.

## 2. Attention Storage Bus (`attention_storage.rs`)

When the context outgrows the M slots, the slot that gets evicted is not thrown away: it is written to the
**Attention Storage Bus**, a large store (e.g. 4,096 entries per layer) that the model can call into.

- **Direct-indexed, never searched.** Like `knowledge.rs`, every read/write jumps straight to one address. The
  model learns a discrete address code for each memory (e.g. one of 4,096 buckets). Searching the whole store
  would grow with context length and quietly bring back `T × T`; direct indexing keeps it constant.
- **Reading:** a token's query produces an address code, the bus returns that entry, and it joins the M slots as
  one extra candidate in the slot softmax.
- **Training the address choice:** picking a bucket is a discrete choice, so it needs a known trick
  (straight-through estimator or Gumbel-softmax). This is the main research risk of the bus, so it comes after
  Cosmic Attention is proven.

Scaling context then means growing the bus (cheap memory), not the per-token compute.

## 3. Test plan (cheap first)

**Phase 0 — prove the idea (minutes per run).** Small A/B, identical data/seed/steps: v0.7 block vs V2 block
(Cosmic Attention, no bus yet), on the drill + v5 Three.js corpus with 20% replay. Pass gates:

| Gate | v0.7 today | V2 must show |
| :--- | :--- | :--- |
| Causality QA | `past_diff = 0` | `past_diff = 0` |
| Prompt-shuffle gap (drills) | +9% (200m) | a large gap, target ≥ +50% |
| Drill attribute accuracy (shape/colour/count/material) | not measured | measured, clearly above v0.7 |
| Needle recall (4,096 tokens) | 100% (knowledge.rs) | no regression |
| Speed | baseline tok/s | within ~25% of v0.7 |

**Phase 1 — the bus.** Add `attention_storage.rs` once Phase 0 passes; test on long-context recall beyond what
M slots can hold.

**Phase 2 — scale within the budget.** The real V2 model is sized so it gets enough passes over the corpus in a
few hours. For a narrow synthetic corpus (~37M tokens for `cosmic_omni_v5`), what matters is epochs over that
data, not web-scale token counts. Measured throughput today:

| Size | Measured speed | Tokens per hour | 3 epochs of 37M tokens |
| :--- | :---: | :---: | :---: |
| 50M dense | ~45K tok/s | ~160M | ~40 min |
| 300M dense | ~9.1K tok/s | ~33M | ~3.4 h |
| ~1B (300M-active MoE) | ~4.7K tok/s | ~17M | ~6.5 h |
| 4.13B MoE | ~1.0K tok/s | ~3.6M | ~31 h |

V2's cost on top of these is measured in Phase 0. The target size is picked from these numbers once V2's speed
is known; the sessions stay at a few hours.

## Phase 0 results (2026-12-04, `run_phase0_v2.bat`, gpupc)

50M dense (`L=10, D=640`), `--aligned --batch 16 --seq 512`, `cosmic_omni_v6` phase A data (drills + minimal pairs
+ short v5 Three.js + 20% replay), from scratch, same seed, **12 minutes each** (equal compute). Arm A = v0.7 block
(`--slots 0`), arm B = Cosmic Attention with 64 slots x 64 (`--slots 64`, `60.73M` params vs `58.67M`).

Implementation QA: CUDA kernels vs CPU reference `6.6e-8`, gradients vs finite differences `1.8e-8` (relative),
`0` failed checks, `past_diff = 0`. With `--slots 0` the new binary reproduces the 200m eval exactly (`0.3430`).

| Metric | A: v0.7 block | B: 64 slots |
| :--- | :---: | :---: |
| Speed (T = 512) | `25.4K tok/s` | `17.2K tok/s` (`-33%`) |
| Tokens in 12 min | `18.31M` | `12.37M` |
| Final val BPC (256 fixed examples) | `0.1497` | `0.1586` |
| Shuffle gap, drills (correct → wrong prompt) | `0.0747 → 0.3177` (`+325%`) | `0.0807 → 0.3335` (`+313%`) |
| Shuffle gap, other Three.js | `0.0623 → 0.2031` (`+226%`) | `0.0674 → 0.1950` (`+189%`) |
| Drill attribute accuracy (74 prompts, temp 0.1) | `56.0%` mean, `0%` all-exact | `54.4%` mean, `8.1%` all-exact |
| ... count / shape / colour / hex | `85 / 99 / 24 / 19%` | `54 / 96 / 28 / 23%` |
| ... material / layout / animation | `28 / 45 / 92%` | `82 / 36 / 61%` |
| Needle recall (T = 4,096, 90 s) | `100.00%` (1,684 steps) | `14.55%` (235 steps) |

**Honest verdict: Phase 0 does not pass.**

- **The premise was wrong at this scale.** A 50M v0.7 block trained for 12 minutes on drill-heavy data reads the
  prompt strongly (a wrong prompt raises its loss `+325%`, against `+9%` for the 4B 200m). The 4B's prompt
  blindness is undertraining, not a missing mechanism.
- **Cosmic Attention v1 ties, it does not win:** about the same loss, shuffle gap and attribute accuracy on 33%
  fewer tokens (better on material and all-exact, worse on count and animation).
- **It fails two gates:** speed (`-33%` at T = 512, ~7x fewer steps at T = 4,096) and needle recall (`14.55%`
  vs `100%`; at ~equal steps arm A was already at `99.2%`, so the slots slow down how fast `knowledge.rs` learns).
- The slot kernel runs one GPU block per sequence (B blocks on 34 SMs), so it is badly under-occupied; that is
  the speed gap, not the maths.

## Throughput plan (approved 2026-12-04)

> **Update 2026-12-05 (Talmeez): the "same or less VRAM" rule below is scrapped.** VRAM freed by these steps (CQ: -1.84 GB on
> the 4B) may now be spent on speed (bigger batches) or on a bigger model. The 8 GB card is the only ceiling.

Goal: more useful tokens per hour on the same GPU with **the same or less VRAM** (free VRAM is never spent to buy
speed), so bigger models (4B now, possibly ~6B later) get enough training inside sessions of a few hours. Every
step below states its VRAM effect. Steps run in this order; each gets an A/B or a measurement before the next.

| # | Step | What it does | VRAM effect |
| :---: | :--- | :--- | :--- |
| 0 | **Profile one 4B step** | Time every phase of a training step (GEMMs, MoE routing, PCIe optimizer copies, `knowledge.rs` / memory kernels, GPU idle) so the next steps target the real bottleneck | none |
| 1 | **Sequence packing** | Put several examples back-to-back in each `--aligned` row, resetting all carried state at each boundary (memory recurrence, `knowledge.rs` lookup, slots, embedding conv) so each example still starts at t = 0. Rows today are mostly padding: real tokens fill `78.9%` of 512-token rows, `59.0%` of 768, `44.4%` of 1,024 (the 4B setting) | ~0 (one boundary flag per token) |
| 2 | **Cut optimizer PCIe traffic** | Overlap host transfers with compute, skip experts no token routed to, smaller momentum | neutral or lower |
| 3 | **MoE without host syncs** | Route on the GPU and run experts as grouped GEMMs instead of per-expert launches that wait on the CPU | neutral |
| 4 | **Cosmic Quantization (CQ)** | See below | **lower** (expert weights halved) |

### Cosmic Quantization (CQ)

A quantization scheme built for Cosmic only, from parts Cosmic already has:

- **Train in the shipped format.** Experts live on the GPU as **4-bit Cosmic Compression palettes** (16 learned
  values per block of 64 weights) during training, not only after it. Forward and backward use the 4-bit
  weights, so the model learns with the rounding in the loop (quantization-aware training). Post-training 4-bit
  compression already costs only `+0.003-0.006` BPC with no training on the format.
- **Masters offloaded.** The precise master weights live in pinned CPU RAM next to the Cosmic Optimizer v4 state
  (which is already there). After each step the touched experts are re-quantized to 4 bits and sent to the GPU:
  half the bytes of today's INT8 experts.
- **Router, norms, embeddings and LM head stay BF16.** The router is ~0.02% of the 4B's parameters: quantizing it
  saves nothing and risks flipping expert choices. A **routing-agreement** metric (share of tokens whose top-2
  experts match a BF16 reference) is tracked anyway, gate >= 99% (dropped 2026-12-05, see the step 4 result: it
  stays a diagnostic).

Expert weight memory on the GPU:

| Model | INT8 experts (today) | CQ 4-bit experts |
| :--- | :---: | :---: |
| 4.13B MoE | ~3.8 GB | ~1.9 GB |
| ~6B MoE | ~5.8 GB (does not fit with activations) | ~2.9 GB |

Host RAM is the constraint to watch (gpupc has 16 GB): for ~6B, INT8 masters (~6 GB) + optimizer state (~6 GB)
is ~12 GB; BF16 masters would not fit. For the 4B either fits.

**Gate:** A/B vs INT8 experts on the same data and wall time: val BPC, the Three.js / drill benchmarks, routing
agreement, tok/s and VRAM. CQ ships only if quality holds.

### Step 0 result: profile of one 4B training step (2026-12-04)

Nsight Systems trace of the 4.13B MoE (`--preset 4b --aligned --batch 2 --seq 1024 --accum 4`, `cosmic_omni_v5`),
150 s of training, analysed with `tools/profile_breakdown.py` over the training window only (80 micro-steps).
Raw numbers: `bench/profile/v07_4b_b2s1024.json`. One micro-step (2,048 tokens) takes **1,895 ms** (~1,080 tok/s,
matching the unprofiled runs).

| Where the time goes (per micro-step) | ms | Share |
| :--- | :---: | :---: |
| **Forward matmuls on the slow FP32 path** (`CUBLAS_COMPUTE_32F_PEDANTIC` turns Tensor Cores off: `magma_sgemmEx` + `gemmSN`) | 592 | 31% |
| **Optimizer state over PCIe** (INT8 momentum + scales, 3.37 GB each way, every micro-step, not overlapped) | 552 | 29% |
| GPU idle (waiting on the CPU: 265 blocking `cudaMemcpy` per micro-step, MoE expert counts) | 180 | 9.5% |
| INT8 expert dequant (each expert matrix dequantized 3x per micro-step) | 150 | 8% |
| Optimizer kernels | 156 | 8% |
| Backward matmuls (Tensor Cores) | 97 | 5% |
| Recurrence, `knowledge.rs`, MoE routing, norms, SwiGLU, casts | ~145 | 8% |

Findings:

- **The forward pass never used Tensor Cores.** Forward GEMMs are computed in strict FP32 (`PEDANTIC`), while the
  backward, which does twice the maths, uses Tensor Cores and takes 97 ms. Switching the forward to the same mode
  as the backward is a one-line change with **zero VRAM** cost; the exact causality QA already uses its own
  row-invariant kernel, so it does not depend on this.
- **The optimizer round trip is the second wall.** Zero-VRAM gradient accumulation folds each micro-batch into the
  momentum, so the full momentum crosses PCIe twice per micro-step (4x per optimizer step at `--accum 4`) on the
  compute stream. Overlapping it with compute needs only a second staging buffer the size of one expert matrix
  (~5.5 MB).
- Padding waste (step 1) multiplies all of this: at `--seq 1024` only `44.4%` of the tokens are real.

### Step 0b result: forward GEMMs on Tensor Cores (2026-12-04, `run_tc_fwd_check.bat`)

`linear_fwd_bf16_in` now uses `CUBLAS_COMPUTE_32F` (Tensor Cores, FP32 accumulate, same as the backward) instead
of `CUBLAS_COMPUTE_32F_PEDANTIC`. **VRAM unchanged.**

| Check | Old (pedantic) | New (Tensor Cores) |
| :--- | :---: | :---: |
| 200m eval, 74 fixed drill examples | `0.3430` | `0.3430` (identical) |
| Self-tests + causality QA | pass | pass (`past_diff = 0`, 50M and 4B) |
| 50M dense, 150 s, same seed/data: speed | `25,392 tok/s` | **`43,818 tok/s` (+72.6%)** |
| 50M: steps / tokens in 150 s | `466` / `3.82M` | `803` / `6.58M` |
| 50M: initial eval (same init) | `6.7260` | `6.7260` |
| 50M: final val BPC (256 fixed examples) | `0.2606` | **`0.2239`** |
| 50M VRAM | `2.51 GB` | `2.51 GB` |
| 4B (`--batch 2 --seq 1024 --accum 4`): speed | `~990 tok/s` (Stage 6/7 runs) | **`1,388 tok/s` (+40%)** |
| 4B VRAM | `5.78 GB` | `5.78 GB` |

The 4B gains less than the 50M because its next wall is the optimizer PCIe round trip (step 2).

### Step 1 result: sequence packing (2026-12-04, `--pack`, `run_pack_ab.bat`)

`--pack` (with `--aligned`) fills each training row with whole examples back to back. Every kernel that carries
state along the row now takes the token's position inside its own example and resets at each example start:
embedding conv5 (fwd + both grads), memory recurrence + WIPE (fwd + bwd, WIPE timing on the local position),
`knowledge.rs` (lookup table cleared, both lookups) and Cosmic Attention slots (fwd + chunk-replay bwd). Examples
that do not fit go to the front of the next row, so none is dropped. Evals stay one example per row, so val
numbers are comparable with unpacked runs. **VRAM unchanged** (one `uint16` per token).

**QA (runs at the start of every GPU run):** the same three examples packed in one row vs each in its own row:
every forward output and gradient matches to `1.4e-8`; the packed row *without* the resets differs by `5.2`, so
the test does see a leak; WIPE fires inside each example. Causality QA passes (`past_diff = 0`, 50M and 4B).

| A/B, 150 s each, from scratch, same seed | Unpacked | Packed |
| :--- | :---: | :---: |
| 50M (`--batch 16 --seq 512`, `cosmic_omni_v6`): real tokens in the rows | `73.0%` | `90.5%` |
| 50M: real tok/s | `31,800` | **`39,201` (+23%)** |
| 50M: final val BPC (256 fixed examples) | `0.2424` | **`0.2052`** |
| 4B (`--batch 2 --seq 1024 --accum 4`, `cosmic_omni_v5`): real tokens in the rows | `47.4%` | `86.5%` |
| 4B: real tok/s | `658` | **`1,604` (2.44x)** |
| 4B: final val BPC (64 fixed examples, 26 vs 35 steps) | `3.4371` | **`3.3108`** |
| VRAM | `2.51 GB` / `5.78 GB` | `2.51 GB` / `5.78 GB` |

Honest notes: the fill ratio alone explains `1.83x` of the 4B gain; the rest is a higher raw speed (`1,856` vs
`1,388` tok/s) that I have not pinned down yet (likely fewer experts touched per micro-step early in training,
which skips their optimizer copies), so it should not be counted on. 150 s from scratch is very early training;
the loss gap is directional, the real-token gain is the solid number.

Measured progress on the 4B since the profile: `~550` real tok/s (old engine, unpacked) -> **`1,604`** real tok/s,
same VRAM.

### Step 2 result: optimizer overlap (2026-12-04, default on, `--no-opt-overlap` for the old path, `run_overlap_ab.bat`)

With the pinned-RAM optimizer, every tensor's momentum used to go CPU -> GPU, through the optimizer kernel and back
on the compute stream, so the GPU waited on PCIe. Now the existing staging buffer is split into two halves and
tensors stream through them in chunks: copy-in of one chunk (stream `s_h2d`), the optimizer kernel of another
(compute stream) and copy-out of a third (stream `s_d2h`) run at the same time, ordered by events. Chunked kernel
launches keep the same stochastic-rounding stream (`rng_off`), so the result is bit-identical. **Zero extra VRAM**
(same buffer, rounded up to whole 64-blocks).

**QA:** new start-up self-test `OPTIMIZER OVERLAP` runs one serial and one overlapped update (accumulate + step)
on the largest BF16 trunk tensor (2 chunks) and an INT8 expert tensor: **0 differing bytes** in weights, scales
and host momentum. Causality QA passes.

| A/B, 150 s each, `--pack`, from scratch, same seed | Serial | Overlap |
| :--- | :---: | :---: |
| 50M with pinned-RAM optimizer: real tok/s | `35,914` | **`38,271` (+6.6%)** (GPU-resident optimizer: `39,201`) |
| 50M: final val BPC (256 fixed examples) | `0.2106` | `0.1978` |
| 4B: real tok/s | `1,416` | **`1,568` (+11%)** |
| 4B: final val BPC (64 fixed examples) | `3.3425` | `3.2706` |
| VRAM | `2.46 GB` / `5.78 GB` | `2.46 GB` / `5.78 GB` |

Honest notes: early-training 4B speed varies run to run (an identical serial packed run earlier gave `1,604`), so
the 4B gain is within noise of a single run; the 50M gain is steady over the whole run.

**Re-profile of the 4B (packing + overlap, `bench/profile/v2_4b_pack_overlap.json`):** a micro-step is now
`1,224 ms` (was `1,895 ms`) and carries ~86% real tokens (was ~44%). Kernels take `~800 ms`; the GPU is busy
`93.2%`, so `~340 ms` per micro-step is still copy time that compute does not hide (about two thirds of the
`~510 ms` of transfers). Why: copies only exist in the backward pass, and inside the expert loop each expert's
momentum (5.5 MB, ~0.4 ms over PCIe) takes several times longer than that expert's matmuls, so that loop is
PCIe-bound; hiding the rest would mean prefetching momentum during the forward pass into extra VRAM, which the
VRAM rule rules out. The remaining lever is fewer bytes (smaller momentum).

### Step 2b result: 4-bit momentum (2026-12-04, `--opt4`, opt-in, `run_opt4_ab.bat`)

Fewer bytes over PCIe, as step 2 concluded. Cosmic Optimizer v4 momentum is stored at 4 bits instead of INT8: a sign
bit plus a 3-bit level `k`, value `= ±(k/7)² × block scale` (the existing FP16 per-64 max), so small values get
finer steps than large ones. Encoding uses stochastic rounding between the two neighbouring levels, so the stored
momentum is unbiased on average. Two values share a byte (packed between neighbouring threads with a warp shuffle).
Host momentum goes from `1.06` to `0.56` bytes per parameter. **VRAM unchanged** (the staging buffer only shrinks).
Checkpoints keep the INT8 momentum layout (save expands, load re-encodes), so `--opt4` and INT8 runs resume from
each other's checkpoints.

**QA:** new start-up self-test `4-BIT MOMENTUM`: 16,384 values × 4,096 seeds, z-score of the mean error per value
max `3.89`, RMS `1.011` (unbiased: under 6, about 1), plus level and checkpoint round trips. A 50M `--opt4`
checkpoint resumed as INT8 and as `--opt4` evaluates to the same `2.9037`. Causality QA passes.

| A/B, `--pack`, overlap on, same seed | INT8 momentum | 4-bit momentum |
| :--- | :---: | :---: |
| 50M, pinned-RAM optimizer, from scratch, 300 s: real tok/s | `38,329` | `38,600` (flat: 50M is barely PCIe-bound) |
| 50M: final val BPC (256 fixed examples) | **`0.1608`** | `0.1657` (+3%) |
| 4B, resumed from `200m`, `cosmic_omni_v6`, 600 s: real tok/s | `1,420` | **`1,693` (+19%)** |
| 4B: final val BPC (256 fixed examples; `0.2644` at start) | `0.4034` | `0.2811` |
| Pinned RAM for optimizer state (50M / 4B) | `59 MB` / `4,188 MB` | `31 MB` / **`2,217 MB`** |
| VRAM (50M / 4B) | `2.46 GB` / `5.78 GB` | `2.46 GB` / `5.78 GB` |

Honest notes: one run per arm. The 4B resume used the default 4B peak LR (`1.73e-4`, the `200m` stage ran at
`2e-5`), which knocked both arms' loss up before it recovered; the 4-bit arm recovered further, but that is one
run in an unusual regime, not evidence that 4-bit trains better. Read quality as: a small cost on the 50M, no
visible cost on the 4B. Test runs only; no v0.7 checkpoint was kept.

**Re-profile of the 4B with `--opt4` (`bench/profile/v2_4b_opt4.json`):** PCIe traffic `3.16 -> 2.22 GB` each way
per micro-step; the micro-step under the profiler is `1,197 ms` (was `1,224 ms`; the profiler adds per-call
overhead, the un-profiled runs above show the real +19%). GPU idle `8.5%`: the blocking MoE count round trips
(step 3) are now a larger share.

### Step 3 result: MoE host syncs (2026-12-04, default on, `--no-moe-async` for the old path, `run_moe_async_ab.bat`)

Each MoE layer used to stop the CPU several times per pass: copy the per-expert token counts to the host (blocking),
add them up, copy the offsets back (blocking), and in the backward pass copy counts and offsets to the host again.
Now a one-thread kernel computes the offsets on the GPU, the counts go to a pinned host buffer asynchronously
(the host waits on an event only after the dispatch build and residual copy are queued), and the backward pass
reuses the counts from its own recompute. The counts must still reach the host once per layer per pass, because
they size each expert's GEMMs. VRAM unchanged (128 bytes of pinned RAM).

| Measurement | Old | Async |
| :--- | :---: | :---: |
| `200m` eval on the fixed drill set (74 examples) | `0.3430` | `0.3430` (identical) |
| 4B from scratch, `--pack`, 150 s: real tok/s | `1,646` | `1,630` (no change; within noise) |
| Blocking `cudaMemcpy` calls per micro-step (profile) | `266` | **`7`** |
| GPU idle (profile, `bench/profile/v2_4b_moe_async.json`) | `6.8%` | `6.5%` |

Honest result: the syncs are gone, but they were not what kept the GPU idle. The host queues work far ahead of
a 4B micro-step (~1.2 s), so a blocking count copy only stalls the CPU briefly while the GPU still has queued work.
The remaining `6.5%` idle is elsewhere (the end-of-micro-step optimizer drain, `38 ms`, is the largest single wait).
Kept on by default because it is exact, simpler for later grouped-GEMM work, and removes 259 host stalls per
micro-step at no cost.

### Step 4 result: Cosmic Quantization (2026-12-05, `--sq`, opt-in, `run_sq_ab.bat`, logs in `bench/sq_v1/`)

**Design correction.** The spec above said "4-bit Cosmic Compression palettes (16 learned values per block of 64)".
That format stores 16 BF16 palette values *per block*: 32 B palette + 32 B codes per 64 weights = **1.00 B/param**,
no smaller than INT8 experts (1.03 B/param). It could never halve expert VRAM. What was built keeps the learned
16-value palette but shares **one palette per expert tensor**, plus the existing FP16 block-64 absmax scale:

- GPU copy: weight = `palette[code] * block_scale`, 4-bit codes + 2 B / 64 weights = **0.53 B/param**.
- Palettes: Lloyd-Max fit on the histogram of each tensor's INT8 master (`q / 127` units, 255 distinct values, exact),
  plus a lookup table INT8 value -> nearest code. Re-fit at start-up, after every load and every `--sq-refit N`
  optimizer steps (default 100, step boundary only).
- Masters: the INT8 experts (same layout as today) move to pinned RAM. They cross PCIe only on the last
  micro-step (when the weights change), through the step-2 overlap pipeline (new master staging buffer, the size of
  one tensor). The optimizer kernel updates the master and writes its new 4-bit code in the same pass.
- Checkpoints are unchanged (`CSK7`, INT8 masters): `--sq` runs resume any INT8 checkpoint and save checkpoints any
  INT8 run can resume.
- Requires `--int8-weights --pinned-opt` (the 4b preset has both).
- Start-up self-test `COSMIC QUANTIZATION`: palettes sorted inside [-1, 1] and lookup table = nearest value; GPU
  dequant vs CPU reference bit-identical (`0` mismatches); every code = nearest palette value to its master, at
  start-up and after a real optimizer update (`0` mismatches); CQ vs master relative RMSE `0.09`. The
  `OPTIMIZER OVERLAP` self-test now covers the CQ path too (serial vs overlapped, codes included: `0` bytes differ).
- Routing agreement (`[CQ] routing agreement`, initial and final eval, first 64 fixed examples): share of
  (layer, token) top-2 expert sets that match between the CQ model and a forward pass run from its INT8 masters.

A/B, equal wall time, same seed and data, all with `--pack --opt4`, overlap and async MoE on:

| Run | Experts | Final val BPC (256 fixed ex.) | Real tok/s | VRAM | Routing agreement |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 50M MoE 8E/Top-2, from scratch, 300 s | INT8 | 0.1661 | 32,472 | 2,462 MB | - |
| 50M MoE 8E/Top-2, from scratch, 300 s | **CQ** | **0.1640** | 32,135 (-1%) | **2,397 MB** | 85.9% -> 95.2% |
| 4B from `200m`, `--lr 2e-5`, 600 s | INT8 | 0.2165 (from 0.2644) | 1,685 | 5,915 MB | - |
| 4B from `200m`, `--lr 2e-5`, 600 s | **CQ** | 0.2187 (from 0.2654) | 1,499 (-11%) | **4,037 MB (-1.84 GB)** | 80.7% -> 79.1% |

(VRAM = allocated after init, same measurement for both arms. 4B pinned RAM with CQ: 3.78 GB masters + 2.22 GB
`--opt4` momentum.)

Honest reading:
- **VRAM: target met.** 4B expert storage `~3.9 GB -> 2.0 GB` (1,890 MB codes + 118 MB scales), total `5.78 ->
  3.94 GB`. That headroom is what a ~6B MoE needs.
- **Quality holds.** Quantizing the trained `200m` model straight to CQ costs `+0.001` BPC (0.2644 -> 0.2654) with
  no training; after 10 minutes CQ is within 1% of INT8 on the 4B and ties it on the 50M (single runs each).
- **Speed: -11% on the 4B** (the INT8 masters now travel 3.78 GB each way per optimizer step over PCIe), ~-1% on 50M.
- **Routing-agreement gate (>= 99%) fails:** 95% on the 50M, 79-81% on the 4B. About one in five (layer, token)
  expert pairs differs from what the INT8 masters would pick, yet the loss is the same, so the flips are between
  near-tied experts. The gate as written measures closeness to the masters, which the model never runs; the loss
  and benchmarks are the quality test.
- **Gate decision (Talmeez, 2026-12-05): the >= 99% routing-agreement gate is dropped.** Routing agreement stays
  as a printed diagnostic only. CQ is judged on val BPC vs INT8 and the benchmarks.
- **25-minute CQ stage (2026-12-05, `run_sq_stage25.bat`, log `bench/sq_v1/sq_4b_stage25.log`):** 4B `--sq` from `200m`, `--aligned --pack --opt4 --batch 2 --seq 1024 --accum 4`, WSD peak `2e-5`, `cosmic_omni_v6` (20% replay), 1,500 s: zero spikes, `1,493` real tok/s steady, `3.94 GB` VRAM, running val (24 ex.) `0.1323 -> 0.0924`, **final val `0.2654 -> 0.1991`** (256 fixed ex.; 10-min runs ended at INT8 `0.2165` / CQ `0.2187`), routing diagnostic `78.6%`. Test checkpoint on gpupc: `cosmic_v07_4b_sq_test_2026-12-05-1326.ccosmic` (v0.7 stays paused).
- **CQ benchmarks (`run_bench_sq_test.bat`, needs `--opt4`: without it CQ masters + INT8 momentum need ~7.9 GB pinned RAM and fail on gpupc):** fast Three.js (10 prompts, temp 0.25, same scorer) `200m` code `10/10`, runs `4/10`, pass `0/10` vs CQ test code `9/10`, runs `5/10`, pass `0/10`; prompt-shuffle diagnostic on the 74 fixed drills: CQ test `0.1377 -> 0.1940` (**+41%**, `200m`: `0.3430 -> 0.3736`, +9%), so the 25-min stage on drill-heavy v6 data made the model read the prompt far more (data effect, not CQ itself).
- Status: **opt-in (`--sq`)**. The 25-minute stage and the benchmarks show quality holds; making it the 4B default is Talmeez's call.

Updated order: **0b**, **1**, **2**, **2b**, **3**, **4** done.

### Step 4c result: CQ on by default everywhere + the 2B -> 6B ladder (2026-12-05, logs in `bench/cq_v1/`)

**Rename:** Space Quantization (SQ) is now **Cosmic Quantization (CQ)** (Talmeez, 2026-12-05). Flags `--cq`,
`--no-cq`, `--cq-refit N`; the old `--sq`, `--no-sq`, `--sq-refit` still work as aliases. Code identifiers keep the
`sq_` prefix. Self-test is now `COSMIC QUANTIZATION`.

**Default on every model:** CQ is on unless `--no-cq` is given. It brings the INT8 weight layout and the pinned-RAM
optimizer with it. Dense models were already covered with no new kernels: their FFN is registered as one expert
(E = 1) in the same weight region, so it goes through the same dequant / optimizer path. The trunk (embeddings,
lm_head, router, norms, memory) stays BF16 as before. Resuming a BF16-weight checkpoint (`CSM6`/`CSK6`/`CSV2`)
turns CQ off automatically (they cannot load into the INT8 layout); `--cq` with such a checkpoint is an error.

**A/B (`run_cq_default_ab.bat`, 50M from scratch, 300 s each, `--aligned --pack --batch 16 --seq 512`, cosmic_omni_v6,
`--no-cq` = old default: BF16 weights + optimizer state in VRAM):**

| Model | Arm | Final val BPC (256 ex.) | Real tok/s | VRAM |
| :--- | :--- | :---: | :---: | :---: |
| 50M Dense | `--no-cq` | 0.1643 | 39,450 | 2,574 MB |
| 50M Dense | CQ | 0.1646 | 37,644 (-4.6%) | 2,480 MB |
| 50M MoE 8E/Top-2 (169M) | `--no-cq` | 0.1623 | 34,134 | 2,758 MB |
| 50M MoE 8E/Top-2 (169M) | CQ | 0.1656 (+2%) | 31,950 (-6.4%) | 2,396 MB (-13%) |

Self-test passes on the dense FFN too (`0` dequant / code mismatches, rel RMSE `0.093`). Routing agreement (MoE,
diagnostic): `94.5%` at the end. Single runs each; at 50M CQ costs a few percent of speed for a modest VRAM saving.
It pays off at the big presets.

**Big Sparse MoE ladder (`--preset 2b|3b|4b|5b|6b`):** same trunk as 4b (`D = 1536`, `F_exp = 1792`, Top-2), size set
by layers and default expert count; all default to CQ + 4-bit momentum (`--opt4`) + INT8 masters in host RAM. Smoke
test (`run_ladder_smoke.ps1`, from scratch, 90 s, `--aligned --pack --batch 2 --seq 1024 --accum 4`, cosmic_omni_v6):

| Preset | Shape | Total params | Active / tok | VRAM | Real tok/s | QA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `2b` | L14, 16E | 1.974B | 355M | 2.78 GB | 3,476 | pass |
| `3b` | L16, 22E | 3.046B | 403M | 3.34 GB | 2,467 | pass |
| `4b` | L20, 24E | 4.133B | 499M | 3.94 GB (CQ stage) | 1,493 | pass |
| `5b` | L24, 24E | 4.955B | 596M | 4.41 GB | 1,647 | pass |
| `6b` | L24, 30E | 6.145B | 596M | 5.00 GB | 1,336 | pass |

(90-second tok/s figures include warm-up; the 4b row is from the 25-minute stage.) Every run passed causality QA
(`past_diff = 0`) and the CQ, 4-bit momentum and optimizer-overlap self-tests.

**Page-locked RAM limit:** the first 6b run died at start-up in `cudaMallocHost`. Windows lets CUDA page-lock only
about half of physical RAM (`~7-7.5 GB` on gpupc's 16 GB, measured), and 6b needs `5.67 GB` masters + `3.30 GB`
momentum. Fix: momentum (touched every micro-step) is allocated first; the masters try pinned RAM and fall back to
ordinary pageable RAM (`[CQ] page-locked RAM budget full` line). Masters only cross PCIe on the last micro-step and
every access is a host-side copy, so pageable works, with less copy/compute overlap on that micro-step. 5b still fits
fully pinned (`~7.45 GB`).

## Open questions

- Slot count per layer: 64 vs 128 (Phase 0 tests both).
- Slots per layer vs one shared slot bank across layers.
- Name: "Cosmic V2" is a working name, not final.
