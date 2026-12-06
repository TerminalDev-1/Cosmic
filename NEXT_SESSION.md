# Next session — where things stand (updated 2026-12-06, after CSM2A-1.5B run 6)

Branch: `cosmic-v2`. Everything below is committed and pushed. gpupc is idle.

## CSM2A-1.5B (active model)

- **Naming:** run numbers = old stage numbers. Run 1 = pretraining (`1821`); runs 2+ = post-training (never
  "fine-tuning"): run 2 `1904`, run 3 `2014`, run 4 `2130`, run 5 `2224` (Talmeez, 2026-12-05).
- **Resume target (updated 2026-12-06):** `CSM2A-1.5B-2026-12-06-1731.ccosmic` (run 7 stage 5, step 4399, released on `VoidOSS/CSM2A-1.5B`; Talmeez: final, what is left is architectural). Older note: run 5 `CSM2A-1.5B-2026-12-05-2224.ccosmic` (step 2516, val `0.2104` on `csm2a_v5`). Flags:
  `--preset 1.5b --aligned --pack --batch 4 --seq 2048 --accum 4 --eval-examples 256 --step-stats <csv>` (spike fixes,
  routing bias and router 0.1x LR are on by default) `--attr-weight 3` (needs a marked corpus). Peak LR: run 3 `7.0e-5`,
  run 4 `5.0e-5`, run 5 `4.0e-5` (too hot: running val crept up at the peak). **Run 6 plan:** `--lr 2.5e-5 --decay-frac
  0.6 --eval-running 48` (new flags; peak only for the first 40%).
- **Checkpoints:** save only every 20–25 min (Talmeez): each 3.2 GB save + 4-bit export stalls training ~2.5 min. If a
  run has to be split, resume with `--offset-min M` so the WSD schedule continues.
- **Run 6 (`CSM2A-1.5B-2026-12-05-2351`, `bench/csm2a_v6/`) regressed:** fast bench pass `0/10` (code `7/10`, runs `3/10`);
  the unlit outline lines (`EdgesGeometry`, STYLE "shaded") became a repetition loop and broke run 5's two passes. Wins to
  keep: HTML pages draw the asked colour (first time) and look shaded; metal no longer black; shuffle +629%; no val creep
  at the 2.5e-5 peak with `--decay-frac 0.6`. `2224` stays the resume target until Talmeez picks. Likely next: regenerate
  `csm2a_v6` without the outlines (keep metalness 0.6, highlights, rim light) and redo run 6 from `2224`.
- **Open problems (measured, `bench/csm2a_v5/`, run 5):** fast bench pass `2/10` (code `8/10`, runs `5/10`); rare kinds now
  phrased many ways but still grab the wrong template (tree -> WASD capsule, particles -> cube tower); voxel terrain is
  right but cut off by the 700-token bench cap; HTML pages plan the asked colour in `<think>` and write another in the
  code (plan -> code copy); English loops, stories ignore names, Python `1/2`. Drill shuffle gap keeps growing (+54% ->
  +145% -> +214% -> +385% -> +663% -> +724%). Spike detector flags batch-mix noise on mixed corpora (re-tune on
  `bench/csm2a_v4/stepstats_s4.csv`; parked by Talmeez).
- **Spike checks:** `python tools/step_stats_view.py <csv>` (fixed detector; `--selftest` on the CSVs in `bench/`).
- **gpupc files:** `CSM2A-1.5B-2026-12-05-1623/1821/1904/2014/2130/2224/2351` (+`_cb4`), milestone `csm2a_1p5b_s4_20m` (+`_cb4`, ask before deleting), v0.7 `200m`, v0.6 `190m` (+`_cb4`). The
  in-between milestones were deleted (Talmeez, 18.94 GB): they are no longer uploaded to Hugging Face.

## Throughput plan status (`COSMIC_V2.md`, "Throughput plan")

| Step | What | Status | Result |
| :---: | :--- | :--- | :--- |
| 0 | Profile one 4B step | done | 1,895 ms / micro-step; forward GEMMs off Tensor Cores and PCIe optimizer copies were the walls |
| 0b | Forward GEMMs on Tensor Cores | done (default) | 50M +72%, 4B +40% |
| 1 | Sequence packing (`--pack`) | done (opt-in flag) | 4B real tok/s 2.44x (row fill 47% -> 87%) |
| 2 | Optimizer overlap | done (default) | 4B +11%, bit-identical |
| 2b | 4-bit momentum (`--opt4`) | done (opt-in flag) | 4B +19%, pinned RAM 4.19 -> 2.22 GB; 50M val +3% |
| 3 | MoE host syncs | done (default) | exact, no speedup (syncs were not the idle source) |
| 4 | Cosmic Quantization (CQ) | done (**default on every model**, `--no-cq` off) | 4B VRAM 5.78 -> 3.94 GB, val +1%, tok/s -11% |
| 4c | CQ everywhere + 2B -> 6B presets | done | 6b = 6.14B params at 5.00 GB VRAM; 50M dense CQ ties val at -4.6% tok/s |

Best 4B training flags today: `--aligned --pack --batch 2 --seq 1024 --accum 4` (CQ, 4-bit momentum for 2b+, overlap and
async MoE are on by default). VRAM 3.94 GB with CQ (`--no-cq --opt4`: 5.78 GB).

Presets `2b`/`3b`/`5b`/`6b` added 2026-12-05 (see `COSMIC_V2.md` "Step 4c result"). 6b's CQ masters live in pageable RAM
(Windows page-lock limit ~7.5 GB on gpupc), so expect a slower last micro-step there.

## Step 4 Cosmic Quantization: done (2026-12-05, `--sq`, opt-in)

Full write-up in `COSMIC_V2.md` ("Step 4 result"), logs in `bench/sq_v1/`, script `run_sq_ab.bat`.
- 4B VRAM `5.78 -> 3.94 GB`, val within 1% of INT8 after 10 min, real tok/s `-11%` (masters over PCIe).
- Routing agreement is `~80%` on the 4B while the loss holds. Talmeez dropped the >= 99% gate (2026-12-05): it is a
  diagnostic only; CQ is judged on val BPC vs INT8 and benchmarks.
- **25-minute CQ stage (2026-12-05, `run_sq_stage25.bat`, log `bench/sq_v1/sq_4b_stage25.log`):** 4B `--sq` from `200m`, `--aligned --pack --opt4 --batch 2 --seq 1024 --accum 4`, WSD peak `2e-5`, `cosmic_omni_v6` (20% replay), 1,500 s: zero spikes, `1,493` real tok/s steady, `3.94 GB` VRAM, running val (24 ex.) `0.1323 -> 0.0924`, **final val `0.2654 -> 0.1991`** (256 fixed ex.; 10-min runs ended at INT8 `0.2165` / CQ `0.2187`), routing diagnostic `78.6%`. Test checkpoint on gpupc: `cosmic_v07_4b_sq_test_2026-12-05-1326.ccosmic` (v0.7 stays paused).
- **CQ benchmarks (`run_bench_sq_test.bat`, needs `--opt4`: without it CQ masters + INT8 momentum need ~7.9 GB pinned RAM and fail on gpupc):** fast Three.js (10 prompts, temp 0.25, same scorer) `200m` code `10/10`, runs `4/10`, pass `0/10` vs CQ test code `9/10`, runs `5/10`, pass `0/10`; prompt-shuffle diagnostic on the 74 fixed drills: CQ test `0.1377 -> 0.1940` (**+41%**, `200m`: `0.3430 -> 0.3736`, +9%), so the 25-min stage on drill-heavy v6 data made the model read the prompt far more (data effect, not CQ itself).
- Second clean-up 2026-12-05 (Talmeez approved, 11.35 GB freed, 193.9 GB free): CQ test checkpoint, both Phase 0 50M checkpoints
  and the raw Nsight profiles (`prof/`; summaries stay in `bench/profile/`) deleted. Left: `200m`, v0.6 `190m` (+cb4).
- gpupc cleaned on 2026-12-05 (128.4 GB freed, 169.8 GB free): only `200m`, v0.6 `190m` (+cb4), the CQ test checkpoint and the two Phase 0 50M checkpoints remain.
- Next A/Bs (VRAM rule scrapped 2026-12-05): `--sq` with `--batch 3`/`4` vs `2` (spend the freed ~1.8 GB on speed), and `--accum 8` vs `4` (halves master PCIe traffic per token, zero VRAM).
- Possible follow-ups: hide the master PCIe traffic (only upload masters of experts that got tokens this step), and
  size a ~6B MoE into the freed ~1.8 GB.

## Later
- Cosmic Attention slot kernel (speed + needle recall fix, then re-run Phase 0 incl. M = 128) and the Attention Storage Bus:
  **paused** 2026-12-05 (the memory path performed worse in Phase 0); we will come back to them.
- Remaining 4B idle (~6.5%): the end-of-micro-step optimizer drain (~38 ms) is the largest single wait.

## 2026-12-06 afternoon: run 7 (2-hour run) + inference engine
- Run 7 = 4 stages x 30 min from run 5 (2224) on fresh data csm2a_v7a..d (`run_csm2a_run7.bat` stage 1, `run_csm2a_run7b.bat` stages 2-4). Stage 1 = `csm2a_1p5b_r7s1.ccosmic`: val 0.1278, bench 9/5/2, shuffle +662% (level with run 5). Logs `bench/csm2a_v7/`. Rename the final checkpoint to `CSM2A-1.5B-2026-12-06-HHMM` (UK time).
- `--infer` is the Cosmic Inference Engine now (`COSMIC_ENGINE.md`); `--infer-slow` is the old sampler. QA scripts run from `smol_exp\cosmic_dev`. When no training is running, copy `cosmic_dev\cosmic_gpu.dll` and the exe into `smol_exp\cosmic` so both folders agree.
