---
license: apache-2.0
language:
- en
tags:
- cosmic
- rust
- cuda
- moe
- sparse-moe
- zero-attention
- from-scratch
- threejs
- code
---

# Cosmic v0.7 (`4.13B` Sparse MoE, `150-min` checkpoint, Stage 6)

> **Transparency release.** This checkpoint is published so the full training history is public. **Its sample quality regressed compared with the [`125-min`](https://github.com/TerminalDev-1/Cosmic) Stage 5 checkpoint.** The next stage ([`VoidOSS/Cosmic-v0.7-4B-200-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-200-min)) lowered validation loss further, but prompt following is still not there in either checkpoint (see the 200-min card's benchmark).

`150-min` = 150 minutes of wall-clock from-scratch training on one 8 GB **RTX 4060 Ti**. 100% from scratch: zero PyTorch, zero Transformer attention, zero KV cache, zero external-model distillation.

**Author & Copyright:** © 2026 **Talmeez Ahmad** (Apache-2.0) · **Source:** [`TerminalDev-1/Cosmic`](https://github.com/TerminalDev-1/Cosmic)
**Other v0.7 checkpoints:** [`50-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-50-min) · [`75-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-75-min) · [`100-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-100-min) · [`200-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-200-min)

## What changed in Stage 6 (`125m → 150m`)
1. **Engine bug-fix pass.** The `knowledge.rs` recall bus looked up the wrong position in every earlier CUDA checkpoint (it recalled the state *at* the previous occurrence of a token instead of the state *right after* it, which can never encode what came next). Fixed, plus a kernel race, the WIPE backward pass and optimizer rounding. On the real engine, needle recall went from `1.56%` (chance) to `100%`. This checkpoint is the first one trained with the fixed lookup (`--kn-upgrade`, saved as `CSK7`).
2. **New data: `cosmic_omni_v5`.** `48,000` synthetic Three.js examples built from explicit specs (shape, material, color, layout, animation, lighting, interaction). Every one was executed against real three.js and checked against its prompt before it was kept. Mixed with `29,419` replay examples (code, math, logic, identity) so earlier skills are not forgotten. No external model wrote any of it.
3. **1,024-token windows** (`--batch 2 --seq 1024`, same tokens per step as before) so whole Three.js modules fit in one example.

## Honest results
- Clean run: `[QA PASS] past_diff = 0.00e0`, zero loss spikes, `991 tok/s`, `5.78 GB` peak VRAM, `182` steps (`1109` total), about `1,460` training examples seen.
- `FINAL val_BPC = 0.3937` (4-bit: `0.3995`). **Caveat:** at batch 2 the built-in eval only scores 12 fixed validation examples, so this number is noisy and **not comparable** with earlier checkpoints' BPC (different validation set and batch size).
- **Samples got worse.** Switching the recall bus to the fixed lookup means retraining it, and one 25-minute stage was not enough: the model learned the new answer format (a requirements checklist before the code) but often answered the wrong prompt (a torus-knot plan for a cyan cube, `count_words` for a palindrome request, wrong arithmetic).

## Files
- `cosmic_v07_4b_omni_150m_cb4.ccosmic-cb`: 4-bit deployment checkpoint (`3.85 GB`, `RMSE = 0.00127`)
- `cosmic_v07_4b_omni_150m.ccosmic`: full resumable training checkpoint (`8.82 GB`, `CSK7`)
- `cosmic_bpe_6144.cbpe`: BPE-6144 tokenizer
- Full Rust + CUDA source (`src/`, `cuda/cosmic_gpu.cu`, `Cargo.toml`, `build.rs`, `build_cosmic_gpu.bat`)
