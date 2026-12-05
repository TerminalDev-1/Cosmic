# Next session — where things stand (written 2026-12-04, ~23:50 UK)

Branch: `cosmic-v2` (last commit `43a3c21`). Everything below is committed and pushed. gpupc is idle.

## Throughput plan status (`COSMIC_V2.md`, "Throughput plan")

| Step | What | Status | Result |
| :---: | :--- | :--- | :--- |
| 0 | Profile one 4B step | done | 1,895 ms / micro-step; forward GEMMs off Tensor Cores and PCIe optimizer copies were the walls |
| 0b | Forward GEMMs on Tensor Cores | done (default) | 50M +72%, 4B +40% |
| 1 | Sequence packing (`--pack`) | done (opt-in flag) | 4B real tok/s 2.44x (row fill 47% -> 87%) |
| 2 | Optimizer overlap | done (default) | 4B +11%, bit-identical |
| 2b | 4-bit momentum (`--opt4`) | done (opt-in flag) | 4B +19%, pinned RAM 4.19 -> 2.22 GB; 50M val +3% |
| 3 | MoE host syncs | done (default) | exact, no speedup (syncs were not the idle source) |
| 4 | **Space Quantization (SQ)** | **next** | not started |

Best 4B training flags today: `--aligned --pack --opt4 --batch 2 --seq 1024 --accum 4` (overlap and async MoE are on
by default). VRAM 5.78 GB, same as before the plan.

## Next: Space Quantization (step 4)

Design is in `COSMIC_V2.md` ("Space Quantization (SQ)"). In short:
- Expert weights live on the GPU as 4-bit Cosmic Compression palettes (Block-64, learned 16-value palettes), trained
  in, not applied after training. That halves expert weight VRAM vs INT8.
- Full-precision master weights move to pinned RAM and stream through the existing overlap pipeline (step 2) during
  the optimizer update; re-quantize to the palette after each update.
- Router and BF16 trunk stay as they are.
- Gate: routing agreement >= 99% between the SQ model and its full-precision master on the same inputs.

To do, in order (estimate ~1–1.5 h total: steps 0b–3 took ~17–40 min each by commit times; ~25–35 min of
that is fixed gpupc build + equal-time A/B run time, debug rounds are the main risk):
1. Write the implementation spec: kernels (palette dequant in the GEMM path, re-quantize after update), pinned-RAM
   layout and size for masters, VRAM math for 4B and ~6B, checkpoint format.
2. Build it behind a flag (e.g. `--sq`), with start-up self-tests (dequant vs CPU reference, re-quantize round
   trip, overlap exactness).
3. A/B: 50M from scratch and 4B, INT8 experts vs SQ, equal time; report VRAM, pinned RAM, real tok/s, val BPC
   (256 fixed examples), routing agreement.
4. Update `COSMIC_V2.md`, `AGENTS.md`, this file; commit and push.

Rules that apply: same or lower VRAM; sessions of a few hours; v0.7 4B is paused, so 4B runs are tests only (no
checkpoint kept); 4B resume tests need a sane `--lr` (default 4B peak `1.73e-4` knocks the `200m` checkpoint up).

## Later (after SQ)
- Cosmic Attention slot kernel: speed and needle recall fix, then re-run the Phase 0 A/B (including M = 128).
- Attention Storage Bus (`attention_storage.rs`).
- Remaining 4B idle (~6.5%): the end-of-micro-step optimizer drain (~38 ms) is the largest single wait.
