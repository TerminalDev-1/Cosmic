---
license: apache-2.0
library_name: cosmic
pipeline_tag: text-generation
language:
- en
tags:
- cosmic
- csm2a
- sparse-moe
- attention-free
- streaming
- rust
- cuda
- from-scratch
- threejs
- code
---

# CSM2A-1.5B

**CSM2A-1.5B** is a 1.5-billion-parameter sparse Mixture-of-Experts language model built and trained from scratch by Talmeez Ahmad on a single 8 GB consumer GPU (RTX 4060 Ti). It is the first model of **CSM2A**, the second generation of the Cosmic architecture. Everything is written in pure Rust with a native CUDA backend: no PyTorch, no `Q x K^T` self-attention, no distillation from another LLM.

This release is the final checkpoint of the model (**run 7, stage 5**, finished 2026-12-06): `CSM2A-1.5B-2026-12-06-1731`.

## What it is

| | |
| :--- | :--- |
| Parameters | 1,496,097,792 total, about 307M active per token |
| Layers / width | 12 layers, D = 1536, expert FFN 1792, 14 experts, top-2 routing |
| Sequence mixing | Cosmic streaming engine: dual-timescale Scoped Attention, `knowledge.rs` direct-indexed recall, internal WIPE compaction (no token-to-token attention) |
| Vocabulary | BPE-6144 (`cosmic_bpe_6144.cbpe`) |
| Training memory | 3.83 GB VRAM (4-bit Cosmic Quantization on the experts, 4-bit optimizer momentum, optimizer state in pinned RAM) |
| Context used in QA | up to 2,560 tokens |
| License | Apache-2.0, copyright 2026 Talmeez Ahmad |

## Files

| File | Size | What it is |
| :--- | :--- | :--- |
| `CSM2A-1.5B-2026-12-06-1731.ccosmic` | 3.24 GB | Full resumable checkpoint (weights + optimizer state) |
| `CSM2A-1.5B-2026-12-06-1731_cb4.ccosmic-cb` | 1.50 GB | 4-bit Cosmic Compression export, a compact copy for storage and sharing (`RMSE = 0.00117`; reloaded and re-evaluated in the exporting run: val BPC `0.1474` vs `0.1442` full). The engine runs inference from the full `.ccosmic` |
| `cosmic_bpe_6144.cbpe` | small | Tokenizer |
| `src/`, `cuda/`, `Cargo.toml`, `build.rs`, `build_cosmic_gpu.bat` | | Full Rust + CUDA source, including the Cosmic Inference Engine |
| `COSMIC_ENGINE.md` | | Design notes of the stateful one-token decoder |

## How it was trained

Roughly 5.5 hours of total GPU time, all on one RTX 4060 Ti, in short stages with replay mixing:

1. **Pretraining** (60 min from scratch): English stories, FineWeb-Edu passages, verified Three.js programs, basic code and chat.
2. **Post-training runs** (answer-only loss on prompt/answer examples; no reward model, no preference data): five more rounds, ending with **run 7 stage 5** (30 min on `csm2a_v7e`: 7,000 harness-verified Three.js programs, kind-contrast groups, module/HTML-page pairs, minimal pairs, drills, plus about half replay of Python and English). Each Three.js example is checked by executing it against real `three` before it enters the corpus.
3. The attribute tokens that must be copied from the prompt (colour, count, shape, material, animation) get a higher loss weight (`--attr-weight 4`).

No external LLM was used to generate or filter training data.

## What it can do (measured, honest)

All numbers below come from the QA scripts in the source repository, on this exact checkpoint.

- **Three.js** (its strongest area). Held-out benchmark of 10 prompts with unseen shape/animation combinations, scored by executing the model's code (answer cap 1,800 tokens, temp 0.25): **9 answers contain code, 8 run, 3 fully meet the prompt.**
- **Complete HTML pages.** Asked for "a complete HTML page with Three.js that renders two orange glossy cones bobbing" and "a single index.html with a purple torus spinning slowly", it writes a full `<!DOCTYPE html>` page with an import map and module script, which runs with zero console errors and draws the asked colours (orange `0xf97316`, purple `0xa855f7`). It drew 3 cones where 2 were asked.
- **Python.** Correct vowel counter and palindrome checker in the QA set; the second-largest-in-a-list prompt is wrong.
- **Identity.** Knows what it is and who built it.
- **Prompt reading.** Answering with the wrong prompt costs it +721% loss on 74 fixed drills, so it does read the request, but not reliably.

## What it can't do (limitations)

- **General English is weak.** Free-form passages degrade into repetitive or incoherent text; short stories come out fluent but ignore names in the prompt (a "girl named Rosa" becomes "Lily"). Questions like "why is the sky blue" can get an unrelated answer.
- **Loops.** Long generations can fall into repetition loops (the apples word-problem collapses into "apple apple apple"). A repetition penalty of 1.1 hides most loops; 1.2 produces word salad.
- **JavaScript outside Three.js** may come back in Python.
- **Three.js reliability.** Rare object kinds (particle clouds, picking, compound objects) often get the wrong template; many answers run but do not match the requested geometry.
- It is a research model trained for hours, not days. Do not use it for anything that needs reliable answers.

## Running it

You need Windows or Linux with an NVIDIA GPU, Rust, and the CUDA toolkit. Build the CUDA backend with `build_cosmic_gpu.bat`, then:

```
cargo run --release --features gpu -- --gpu --bpe --vocab 6144 --preset 1.5b ^
  --resume CSM2A-1.5B-2026-12-06-1731.ccosmic --infer --batch 1 --seq 2560 ^
  --max-tokens 800 --temp 0.25 --prompts-file prompts.txt train.txt val.txt 1
```

`prompts.txt` holds prompts in the format `<<<COSMIC_PROMPT>>>User: ...
Assistant: ` used by the QA scripts (see `csm2a_live_prompts.txt` in the repo); `train.txt` / `val.txt` are placeholder text files the loader needs. Inference uses the Cosmic Inference Engine (a stateful decoder with constant cost per token, about 150 tokens/s on this card while sharing the GPU, about 450 tokens/s on a free GPU). Inference loads the full `.ccosmic` checkpoint (`--resume`); the engine's own 4-bit weights live in the checkpoint as well (Cosmic Quantization), so it needs about 4 GB of VRAM.

## Citation

```
@misc{csm2a15b,
  title  = {CSM2A-1.5B: an attention-free streaming sparse language model trained from scratch on one 8 GB GPU},
  author = {Talmeez Ahmad},
  year   = {2026},
  note   = {Run 7 stage 5, 2026-12-06}
}
```
