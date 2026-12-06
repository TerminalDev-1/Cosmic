# Cosmic Evo V3 (branch `cosmic-evo-v3`, design stage, started 2026-12-06)

Copyright (c) 2026 Talmeez Ahmad (Apache-2.0). Talmeez's call: V2 is outgrown; the architecture gets rethought so that the model has a real context engine instead of a patched-on lookup table and a hard-coded wipe. Branched from `cosmic-v2` at the CSM2A-1.5B release (`CSM2A-1.5B-2026-12-06-1731`, [`VoidOSS/CSM2A-1.5B`](https://huggingface.co/VoidOSS/CSM2A-1.5B)). Everything below is **planning**; nothing is built yet.

## Why (evidence, `PLATEAU_PLAN.md` Step 0)

Five post-training runs on the same architecture plateaued: prompt-shuffle gap about `+700%` and `3-4/10` benchmark passes since run 5. The model carries nearly everything it reads from the prompt through `knowledge.rs` (drill attribute accuracy `88% -> 25%` with recall off, benchmark `9/8/3 -> 0/0/0`), the weak hop is *prompt -> plan* (reading the request), and the flat one-position-per-token list cannot hold more than the latest occurrence of a token.

## Pillars

0. **Cosmic Context, direct read (rev. 3, Talmeez 2026-12-06: Star Slots dropped from the lead, exact recall no longer a requirement; tokens read the context and the context reads tokens, about 1% cost; see the DECISION block in `COSMIC_ATTENTION_EVO.md`).** Earlier wording (Cosmic Context + Star Slots) follows: the lead design. **Cosmic Context** = one very large, self-cleaning context window (exact tokens, learned fading); **Star Slots** = our attention (a small crew of persistent readers over it; tokens ask the crew, never each other). Earlier wording follows. Small slots (8-64 tokens, kept token for token) are created as the text grows, a learned label finds them, a learned strength makes unused ones fade and get replaced. Replaces `knowledge.rs` and the hard-coded WIPE without any separate wipe step. Rooms below stay as comparison arms.
1. **(Scrapped 2026-12-06, Talmeez: one big pool instead, `COSMIC_ATTENTION_EVO.md`)** Rooms, the context engine (`ROOMS_SPEC.md`): `R` rooms of `S` tokens, constant cost per token, a router that picks which rooms a layer reads, links between rooms (Rooms V2, behind a flag).
2. **Native recall instead of a token table** (`ROOMS_SPEC.md`, "Native recall"): learned addresses inside the rooms, no token ids, no vocabulary limit, and recall that stays crisp (no matrix superposition, Talmeez's objection). A/B against the old table and a small-set-attention fallback.
3. **No WIPE function** (Talmeez: it must be learned natively, nothing gets called): forgetting is the learned fading of slots (`COSMIC_ATTENTION_EVO.md`); the short-range memory already has its own learned forget gate. The "commit gate" in `ROOMS_SPEC.md` is superseded.
4. **PromptReader** (`PLATEAU_PLAN.md`, candidate E): intent registers frozen at the prompt/answer boundary, trained with an auxiliary head on the request fields from our own verified generators.
5. **Kept from V2 / CSM2A:** Scoped Attention (short-range recurrent state, learned input-dependent forget gate), sparse MoE with the routing bias, Cosmic Quantization, Cosmic Optimizer v4, the Cosmic Inference Engine, the harness-verified Three.js corpora. The released `CSM2A-1.5B` stays loadable: new parts start at zero (safe patch) or hand over through path dropout.

## Method (unchanged from Phase 0)

50M A/B at 12 min each (`cosmic_omni_v6`, same seed and data): shuffle gap, drill attribute accuracy, loop rate, needle recall, tok/s, room-hit diagnostic. A part stays only if it earns it. Training sessions stay at a few hours.

## Status

- `PLATEAU_PLAN.md`: diagnostics done, candidates listed.
- `ROOMS_SPEC.md`: Rooms V1/V2, native recall, learned wipe: spec drafted.
- Next: decide the A/B arms (table-in-rooms, address rooms, routed-room attention; fixed vs learned wipe), then build the rooms kernel in `cosmic_dev` on gpupc.
