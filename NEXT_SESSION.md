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
| 4 | Space Quantization (`--sq`) | done (opt-in flag) | 4B VRAM 5.78 -> 3.94 GB, val +1%, tok/s -11% |

Best 4B training flags today: `--aligned --pack --opt4 --batch 2 --seq 1024 --accum 4` (overlap and async MoE are on
by default). VRAM 5.78 GB, same as before the plan.

## Step 4 Space Quantization: done (2026-12-05, `--sq`, opt-in)

Full write-up in `COSMIC_V2.md` ("Step 4 result"), logs in `bench/sq_v1/`, script `run_sq_ab.bat`.
- 4B VRAM `5.78 -> 3.94 GB`, val within 1% of INT8 after 10 min, real tok/s `-11%` (masters over PCIe).
- Routing agreement is `~80%` on the 4B while the loss holds. Talmeez dropped the >= 99% gate (2026-12-05): it is a
  diagnostic only; SQ is judged on val BPC vs INT8 and benchmarks.
- **25-minute SQ stage (2026-12-05, `run_sq_stage25.bat`, log `bench/sq_v1/sq_4b_stage25.log`):** 4B `--sq` from `200m`, `--aligned --pack --opt4 --batch 2 --seq 1024 --accum 4`, WSD peak `2e-5`, `cosmic_omni_v6` (20% replay), 1,500 s: zero spikes, `1,493` real tok/s steady, `3.94 GB` VRAM, running val (24 ex.) `0.1323 -> 0.0924`, **final val `0.2654 -> 0.1991`** (256 fixed ex.; 10-min runs ended at INT8 `0.2165` / SQ `0.2187`), routing diagnostic `78.6%`. Test checkpoint on gpupc: `cosmic_v07_4b_sq_test_2026-12-05-1326.ccosmic` (v0.7 stays paused).
- **SQ benchmarks (`run_bench_sq_test.bat`, needs `--opt4`: without it SQ masters + INT8 momentum need ~7.9 GB pinned RAM and fail on gpupc):** fast Three.js (10 prompts, temp 0.25, same scorer) `200m` code `10/10`, runs `4/10`, pass `0/10` vs SQ test code `9/10`, runs `5/10`, pass `0/10`; prompt-shuffle diagnostic on the 74 fixed drills: SQ test `0.1377 -> 0.1940` (**+41%**, `200m`: `0.3430 -> 0.3736`, +9%), so the 25-min stage on drill-heavy v6 data made the model read the prompt far more (data effect, not SQ itself).
- gpupc cleaned on 2026-12-05 (128.4 GB freed, 169.8 GB free): only `200m`, v0.6 `190m` (+cb4), the SQ test checkpoint and the two Phase 0 50M checkpoints remain.
- Next A/Bs (VRAM rule scrapped 2026-12-05): `--sq` with `--batch 3`/`4` vs `2` (spend the freed ~1.8 GB on speed), and `--accum 8` vs `4` (halves master PCIe traffic per token, zero VRAM).
- Possible follow-ups: hide the master PCIe traffic (only upload masters of experts that got tokens this step), and
  size a ~6B MoE into the freed ~1.8 GB.

## Later
- Cosmic Attention slot kernel: speed and needle recall fix, then re-run the Phase 0 A/B (including M = 128).
- Attention Storage Bus (`attention_storage.rs`).
- Remaining 4B idle (~6.5%): the end-of-micro-step optimizer drain (~38 ms) is the largest single wait.
