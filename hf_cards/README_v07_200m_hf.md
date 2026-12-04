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

# Cosmic v0.7 (`4.13B` Sparse MoE, `200-min` checkpoint, Stage 7)

`200-min` = 200 minutes of wall-clock from-scratch training on one 8 GB **RTX 4060 Ti**. 100% from scratch: zero PyTorch, zero Transformer attention, zero KV cache, zero external-model distillation.

**Author & Copyright:** © 2026 **Talmeez Ahmad** (Apache-2.0) · **Source:** [`TerminalDev-1/Cosmic`](https://github.com/TerminalDev-1/Cosmic)
**Other v0.7 checkpoints:** [`50-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-50-min) · [`75-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-75-min) · [`100-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-100-min) · [`150-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-150-min) (transparency release, regressed)

## Architecture
`4,132,721,664` total / `499.41M` active parameters per token: `L=20, D=1536`, Sparse MoE `24` experts / top-2 (`F_exp=1792`), BF16 shared trunk + Block-64 INT8 experts, pinned-RAM Cosmic Optimizer v4. No attention: each layer is a gated per-channel recurrence (ScopedAttention v2, half-lives 2 to 1,024 tokens) plus the `knowledge.rs` exact-token recall bus.

## How this checkpoint was trained
- **Stage 6 (`125m → 150m`, 25 min):** switched on the fixed `knowledge.rs` induction lookup (the old lookup recalled the wrong position; needle recall `1.56% → 100%` on the real engine) and moved to the new `cosmic_omni_v5` data at 1,024-token windows. Samples regressed while the recall bus retrained (see the `150-min` card).
- **Stage 7 (`150m → 200m`, 50 min, this checkpoint):** same data, WSD schedule (5% warmup, flat, cosine decay over the last 30%) at a stepped-down peak LR of `2.0e-5`. `[QA PASS] past_diff = 0.00e0`, zero loss spikes, `990 tok/s`, `5.78 GB` peak VRAM, `363` steps (`1472` total), about `2,900` examples seen.
- **Data, `cosmic_omni_v5`:** `48,000` synthetic Three.js tasks built from explicit specs (13 shapes, 10 material styles, 36 named colors plus hex, 5 layouts, 9 animations, lighting, shadows, OrbitControls, resize, fog, compound objects, particles, InstancedMesh, raycast picking, keyboard movement, "edit this code" tasks, debugging Q&A). Every example was executed against real three.js and checked against its own prompt before it was kept. Mixed with `29,419` replay examples (code, math, logic, identity). No external model wrote any of it.

## Results
| | Stage 6 (`150-min`) | **Stage 7 (`200-min`)** |
|---|---|---|
| Final val BPC (same 12 fixed examples) | `0.3937` | **`0.3231`** |
| 4-bit val BPC | `0.3995` | **`0.3277`** |

The built-in eval scores only 12 fixed validation examples at batch 2, so treat BPC as a rough signal. It is not comparable with checkpoints before `150-min`.

## Held-out Three.js benchmark (honest)
10 prompts from the held-out `bench/threejs_v1` set (unseen shape × animation pairs and unseen phrasings), scored by running the model's code against real three.js and checking it against the prompt. Live viewer: [`demos/v07_200m`](https://github.com/TerminalDev-1/Cosmic/tree/main/demos/v07_200m).

| Sampling | Has code | Code runs | Meets the prompt |
|---|:---:|:---:|:---:|
| temp `0.25` | 8/10 | 4/10 | **0/10** |
| temp `1.0` | 6/10 | 0/10 | **0/10** |

**What this means:** the model has learned the answer *format* (a `<think>` requirements checklist, then a clean exported function), but it **does not follow the prompt yet**. At temp `0.25` its plans mostly default to the most common training pattern (a gold single mesh at the origin) whatever was asked: an icosahedron for "12 crates", a sphere for "a lavender cone controlled by WASD" (it did get the lavender color right), and Python for 2 of the 10 Three.js prompts. Temp `1.0` mostly breaks the syntax. Training has shown the model only about `2,900` of the `77,419` training examples so far, so this checkpoint is a work in progress, not a usable Three.js assistant.

## Files
- `cosmic_v07_4b_omni_200m_cb4.ccosmic-cb`: 4-bit deployment checkpoint (`3.85 GB`, `RMSE = 0.00127`, `delta = +0.0046` BPC)
- `cosmic_v07_4b_omni_200m.ccosmic`: full resumable training checkpoint (`8.82 GB`, `CSK7`)
- `cosmic_bpe_6144.cbpe`: BPE-6144 tokenizer
- Full Rust + CUDA source (`src/`, `cuda/cosmic_gpu.cu`, `Cargo.toml`, `build.rs`, `build_cosmic_gpu.bat`)

## Run it
```
cargo build --release --features gpu
cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --infer --batch 1 --seq 1024 --temp 0.25 --max-tokens 700 ^
  --resume cosmic_v07_4b_omni_200m.ccosmic --prompt "User: Write a Three.js function that adds a spinning cyan cube.\nAssistant: <think>\n" <train.txt> <val.txt> 1
```
