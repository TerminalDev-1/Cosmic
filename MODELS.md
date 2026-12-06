# `MODELS.md` — Cosmic Model & Checkpoint Registry

> **Maintainer & Copyright:** © 2026 Talmeez Ahmad (Apache-2.0)  
> **Architecture:** Pure-Rust + Native CUDA FFI (Zero PyTorch, Zero `Q × K^T` Attention, Zero KV Cache)  
> **Rule:** Newest active row at the top of **Active Models** is the default resume target unless Talmeez explicitly specifies another checkpoint.

---

## Active Models (CSM2A, second-generation engine, branch `cosmic-v2`)

| Model | Architecture | Total / Active Params | Latest Checkpoint (`gpupc`) | Step | Corpus & Val BPC | 4-Bit Export (`RMSE` / BPC) | Peak VRAM | Status |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- | :---: | :--- |
| **`CSM2A-1.5B-2026-12-06-1731`** (run 7 stage 5, **FINAL, released** at [`VoidOSS/CSM2A-1.5B`](https://huggingface.co/VoidOSS/CSM2A-1.5B)) | same | same | `CSM2A-1.5B-2026-12-06-1731.ccosmic` (`3.24 GB`) | `4399` | `csm2a_v7e` (`0.1442`, 256 ex.) | `..._cb4.ccosmic-cb` (`1.50 GB`, `0.00117` / `0.1474`) | `3.83 GB` | **Default resume target.** Long-cap fast bench code `9/10`, runs `8/10`, pass `3/10`; shuffle +721%; HTML pages run clean and draw the asked colours; Python vowels / palindrome right; general English still loops, stories ignore names. Stages 1-4 of run 7 were not kept as releases (stage 2 `0.1250`, stage 3 `0.1223`, stage 4 `0.1205` on the `csm2a_v7a` val) |
| `CSM2A-1.5B-2026-12-05-2351` (run 6, post-training, shaded data) | same | same | `CSM2A-1.5B-2026-12-05-2351.ccosmic` (`3.24 GB`) | `2907` | `csm2a_v6` (`0.1325`, 256 ex.) | `..._cb4.ccosmic-cb` (`1.43 GB`, `0.00118` / `0.1358`) | `3.83 GB` | **Regressed:** fast bench pass `0/10`, code `7/10`, runs `3/10` (unlit outline lines loop); shuffle +629%; first HTML pages that draw the asked colour, shaded |
| **`CSM2A-1.5B-2026-12-05-2224`** (run 5, post-training) | same | same | `CSM2A-1.5B-2026-12-05-2224.ccosmic` (`3.24 GB`) | `2516` | `csm2a_v5` (`0.2104`, 256 ex.) | `..._cb4.ccosmic-cb` (`1.43 GB`, `0.00119` / `0.2127`) | `3.83 GB` | Fast bench pass `2/10`, code `8/10`, runs `5/10`; shuffle +724%; voxel terrain and Python vowels now right; HTML colours still wrong; English loops |
| `CSM2A-1.5B-2026-12-05-2130` (run 4, post-training) | same | same | `CSM2A-1.5B-2026-12-05-2130.ccosmic` (`3.24 GB`) | `2106` | `csm2a_v4` (`0.1767`, 256 ex.) | `..._cb4.ccosmic-cb` (`1.43 GB`, `0.00120` / `0.1783`) | `3.83 GB` | Run 4 reference. `--attr-weight 3`; fast bench pass `2/10` (first ever), runs `5/10`; drill shuffle +663%; HTML pages 2/2 run, plan right colour but code another; Python 0/2 |
| `CSM2A-1.5B-2026-12-05-2014` (post-training run 3, ex-Stage 3) | same | same | `CSM2A-1.5B-2026-12-05-2014.ccosmic` (`3.24 GB`) | `1578` | `csm2a_v3` (`0.0854`, 256 ex.) | `..._cb4.ccosmic-cb` (`1.43 GB`, `0.00121` / `0.0863`) | `3.83 GB` | Run 2 reference. First complete `<!DOCTYPE html>` pages (2/2, both run); bench runs `5/10`, pass `0/10`; drill shuffle +385%; Python and English regressed |
| `CSM2A-1.5B-2026-12-05-1904` (Stage 2) | Sparse MoE `14E/Top-2`, L12 `D=1536`, CQ 4-bit experts + INT8 masters in host RAM, 4-bit momentum, expert-balance routing bias (`RBIA`) + router LR 0.1x | `1.496B` / `307.01M` | `CSM2A-1.5B-2026-12-05-1904.ccosmic` (`3.24 GB`) | `1168` | `csm2a_v2` (`0.3614`, 256 ex.) | `..._cb4.ccosmic-cb` (`1.43 GB`, `0.00122` / `0.3636`) | `3.83 GB` | Stage 2 reference. Bench runs `4/10`, pass `0/10`; drill shuffle +214%; no complete-HTML pages |
| `CSM2A-1.5B-2026-12-05-1821` (Stage 1, spike fixes) | same | same | `CSM2A-1.5B-2026-12-05-1821.ccosmic` | `825` | `csm2a_v1` (`0.4392`) | `0.00122` / `0.4406` | `3.83 GB` | Stage 1 reference; bench runs `3/10`, shuffle +145% |
| `CSM2A-1.5B-2026-12-05-1623` (original Stage 1) | same, before the spike fixes | same | `CSM2A-1.5B-2026-12-05-1623.ccosmic` | `829` | `csm2a_v1` (`0.4891`) | `0.00124` / `0.4917` | `3.83 GB` | Superseded (two loss spikes) |

Details: `AGENTS.md` (CSM2A-1.5B section), logs in `bench/csm2a_v1/` and `bench/csm2a_v2/`.

## Paused Models (`Cosmic v0.7`)

| Model | Architecture | Total / Active Params | Latest Checkpoint (`gpupc`) | Step | Corpus & Val BPC | 4-Bit Export (`RMSE` / BPC) | Peak VRAM | Status |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- | :---: | :--- |
| **`Cosmic v0.7` (`4.13B`)** | Sparse MoE `24E/Top-2`, Hybrid `BF16` Trunk + `Block-64 INT8-SR` Experts + Pinned-RAM `Cosmic Opt v4`, `ScopedAttention v2`, fixed `knowledge.rs` induction lookup, `<\|eot\|>`, `--aligned` | `4.13B` / `499.41M` | `cosmic_v07_4b_omni_225m.ccosmic` (`8.82 GB`, `CSK7`; not on gpupc anymore, only `200m` is kept) | `1646` | `cosmic_omni_v6` (`0.1422` flair val) | `cosmic_v07_4b_omni_225m_cb4.ccosmic-cb` (`3.85 GB`, `0.00127` / `0.1534`) | `5.84 GB` | **Dead End (paused `2026-12-04`): not trained further; best generation checkpoint `200m` at [`VoidOSS/Cosmic-v0.7-4B-200-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-200-min). Work moved to throughput and Cosmic V2.** |

### Stage 8 (`200m → 225m`, done) and what's next
- **Stage 8:** `cosmic_omni_v6` (prompt-binding drills + minimal pairs, then visual-flair shaders / pendulums / showcase scenes, `20%` replay), steps `1472 → 1646`. Loss fell (flair val `1.1525 → 0.1422`) but the held-out Three.js benchmark regressed: `0/10` fast prompts run (`200m`: `4/10`), `0/4` flair prompts run (`demos/v07_225m`).
- **Prompt-shuffle diagnostic (`tools/prompt_shuffle_diag.py`):** a wrong prompt raises answer loss only `10–15%` on both `200m` and `225m`, so the model leans on template priors instead of the request.
- **Resume target:** `200m` (`step = 1472`): it is the only v0.7 checkpoint left on gpupc after the `2026-12-05` clean-up (`225m` is gone).

---

## Frozen / Alpha-Only Models (`Cosmic v0.6`)

> **Status:** `Cosmic v0.6` is **Frozen / Alpha-Only** — no formal GA release is planned unless Talmeez explicitly revisits it later. `cosmic_v06_1b_omni_190m.ccosmic` is the final checkpoint of `v0.6`.

| Model | Architecture | Total / Active Params | Checkpoint | Step | Corpus & Val BPC | 4-Bit Export | Hugging Face | Status |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **`Cosmic-Alpha-v0.6-1B-190-min`** | Sparse MoE `8E/Top-2`, `BF16-SR` + `Cosmic Opt v4`, `BPE-6144` | `980.63M` / `320.03M` | `cosmic_v06_1b_omni_190m.ccosmic` (`2.86 GB`, `CSM6`) | `3,202` | `cosmic_omni_v3` (`0.6979`) | `cosmic_v06_1b_omni_190m_cb4.ccosmic-cb` (`935.2 MB`, `0.7023`) | [`VoidOSS/Cosmic-Alpha-v0.6-1B-190-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B-190-min) | **Final `v0.6` Checkpoint (Frozen / Alpha-Only)** |
| **`Cosmic-Alpha-v0.6-1B-140-min`** | Sparse MoE `8E/Top-2`, `BF16-SR` + `Cosmic Opt v4`, `BPE-6144` | `980.63M` / `320.03M` | `cosmic_v06_1b_omni_140m.ccosmic` (`2.86 GB`, `CSM6`) | `2,348` | `cosmic_omni_v2` (`0.6348`) | `cosmic_v06_1b_omni_140m_cb4.ccosmic-cb` (`935.2 MB`, `0.6372`) | [`VoidOSS/Cosmic-Alpha-v0.6-1B-140-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B-140-min) | **Published Alpha Milestone** (beat `Gemma-3-1B` in live Three.js cube test) |
| **`Cosmic-Alpha-v0.6-1B` (`90m`)** | Sparse MoE `8E/Top-2`, `BF16-SR` + `Cosmic Opt v4`, `BPE-6144` | `980.63M` / `320.03M` | `cosmic_v06_1b_omni_90m.ccosmic` (`2.86 GB`, `CSM6`) | `1,494` | `cosmic_omni` (`0.8410`) | `cosmic_v06_1b_omni_90m_cb4.ccosmic-cb` (`935.2 MB`) | [`VoidOSS/Cosmic-Alpha-v0.6-1B`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B) | **Published Alpha Milestone** |

---

## Earlier Research Milestones (`Cosmic v0.1` → `v0.5`)

| Model | Architecture | Params | Corpus & Val BPC | VRAM | Hugging Face | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **`Cosmic-v0.5-50M-FineWebEdu`** | Dense `BF16-SR` + `V-Opt v3`, `BPE-2048` | `53.43M` | `FineWeb-Edu` (`1.5698` in 15m) | `2.24 GB` | [`VoidOSS/Cosmic-v0.5-50M-FineWebEdu`](https://huggingface.co/VoidOSS/Cosmic-v0.5-50M-FineWebEdu) | Matched/beat PyTorch `FlashRoPE-TF` at equal tokens in `2.21×` less VRAM |
| **`Cosmic v0.5 [500M Dense]`** | Dense `BF16-SR` + `V-Opt v3`, `BPE-2048` | `501.81M` | `FineWeb-Edu` (`1.6115` in 1h) | `3.45 GB` | Local `gpupc` | Proved `500M` from-scratch VRAM headroom on 8 GB GPU |
| **`Cosmic v0.5 [1B Dense]`** | Dense `BF16-SR` + `V-Opt v3`, `BPE-2048` | `1.024B` | `FineWeb-Edu` (`3.38` in 30s) | `4.86 GB` | Local `gpupc` | First `1B` dense from-scratch run on 8 GB RTX 4060 Ti |
| **`Cosmic v0.3 [10M]`** | Dense `BF16` + `V-Opt v2`, char-level | `10.76M` | `TinyStories` (`0.8775` in 3m) | `3.96 GB` | Local `gpupc` | `1.37×` faster & `-0.0578 BPC` better than PyTorch `FlashRoPE-TF` |
| **`Cosmic v0.2 [0.38M CPU]`** | Pure-Rust 16-core CPU, zero GPU | `0.38M` | `TinyStories` (`1.7870` in 3m) | `0 GB` (CPU) | Local `gpupc` | `23.8K tok/s` pure CPU, `3.74M` surgical `knowledge.rs` recalls |
