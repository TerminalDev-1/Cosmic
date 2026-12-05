# Next session — where things stand (updated 2026-12-05, after step 4)

Branch: `cosmic-v2`. Everything below is committed and pushed. gpupc is idle.

## Throughput plan status (`COSMIC_V2.md`, "Throughput plan")

| Step | What | Status | Result |
| :---: | :--- | :--- | :--- |
| 0 | Profile one 4B step | done | 1,895 ms / micro-step; forward GEMMs off Tensor Cores and PCIe optimizer copies were the walls |
| 0b | Forward GEMMs on Tensor Cores | done (default) | 50M +72%, 4B +40% |
| 1 | Sequence packing (`--pack`) | done (opt-in flag) | 4B real tok/s 2.44x (row fill 47% -> 87%) |
| 2 | Optimizer overlap | done (default) | 4B +11%, bit-identical |
| 2b | 4-bit momentum (`--opt4`) | done (opt-in flag) | 4B +19%, pinned RAM 4.19 -> 2.22 GB; 50M val +3% |
| 3 | MoE host syncs | done (default) | exact, no speedup (syncs were not the idle source) |
| 4 | Space Quantization (`--sq`) | done (opt-in flag) | 4B VRAM 5.78 -> 3.94 GB, val +1%, tok/s -11%; routing gate fails |

Best 4B training flags today: `--aligned --pack --opt4 --batch 2 --seq 1024 --accum 4` (overlap and async MoE are on
by default). VRAM 5.78 GB, same as before the plan.

## Step 4 Space Quantization: done (2026-12-05, `--sq`, opt-in)

Full write-up in `COSMIC_V2.md` ("Step 4 result"), logs in `bench/sq_v1/`, script `run_sq_ab.bat`.
- 4B VRAM `5.78 -> 3.94 GB`, val within 1% of INT8 after 10 min, real tok/s `-11%` (masters over PCIe).
- Routing-agreement gate (>= 99%) fails (4B `~80%`) although the loss holds. Open decision for Talmeez: drop or
  relax that gate, or try to raise agreement (e.g. finer palettes / block-32 scales, at some VRAM cost).
- Before making `--sq` default: one longer run (a 25-30 min stage) and the Three.js / drill benchmarks.
- Possible follow-ups: hide the master PCIe traffic (only upload masters of experts that got tokens this step), and
  size a ~6B MoE into the freed ~1.8 GB.

## Later
- Cosmic Attention slot kernel: speed and needle recall fix, then re-run the Phase 0 A/B (including M = 128).
- Attention Storage Bus (`attention_storage.rs`).
- Remaining 4B idle (~6.5%): the end-of-micro-step optimizer drain (~38 ms) is the largest single wait.
