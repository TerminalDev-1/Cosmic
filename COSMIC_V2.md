# Cosmic V2 — Design Plan (working name)

Copyright (c) 2026 Talmeez Ahmad (Apache-2.0). Branch: `cosmic-v2`. Status: **design, nothing built yet.**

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

## 1. Cosmic Attention (replaces Scoped Attention's role as the long-range path)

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

## Open questions

- Slot count per layer: 64 vs 128 (Phase 0 tests both).
- Slots per layer vs one shared slot bank across layers.
- Name: "Cosmic V2" is a working name, not final.
