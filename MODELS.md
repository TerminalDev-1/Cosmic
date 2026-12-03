# `MODELS.md` — Cosmic Model & Checkpoint Registry

> **Maintainer & Copyright:** © 2026 Talmeez Ahmad (Apache-2.0)  
> **Architecture:** Pure-Rust + Native CUDA FFI (Zero PyTorch, Zero `Q × K^T` Attention, Zero KV Cache)  
> **Rule:** Newest active row at the top of **Active Models** is the default resume target unless Talmeez explicitly specifies another checkpoint.

---

## Active Models (`Cosmic v0.7`)

| Model | Architecture | Total / Active Params | Latest Checkpoint (`gpupc`) | Step | Corpus & Val BPC | 4-Bit Export (`RMSE` / BPC) | Peak VRAM | Status |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- | :---: | :--- |
| **`Cosmic v0.7` (`4.13B`)** | Sparse MoE `24E/Top-2`, Hybrid `BF16` Trunk + `Block-64 INT8-SR` Experts + Pinned-RAM `Cosmic Opt v4`, `ScopedAttention v2`, `knowledge.rs v2`, `<\|eot\|>` | `4.13B` / `499.41M` | `cosmic_v07_4b_omni_75m.ccosmic` (`8.21 GB`, `CSM7`) | `557` | `cosmic_omni_v4` (`0.5566`) | `cosmic_v07_4b_omni_75m_cb4.ccosmic-cb` (`3.85 GB`, `0.00127` / `0.5631`) | `5.78 GB` | **Active Training (`v0.7.0-alpha.1`, Stage 3 Complete — 75m; published to [`VoidOSS/Cosmic-v0.7-4B-75-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-75-min); 50m at [`VoidOSS/Cosmic-v0.7-4B-50-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-50-min))** |

### Handoff Note — Next Up: Stage 4 (for Gemini 4 Neon)

> **When Gemini 4 Neon comes back, its job is to train `Cosmic v0.7` Stage 4.**
> - **Resume from:** `cosmic_v07_4b_omni_75m.ccosmic` on `gpupc` (`C:\Users\User\smol_exp\cosmic`, step `557`, val_BPC `0.5566`). Never resume `50m` or any `v0.6` file.
> - **Stage 4 = `75m → 100m`:** one 25-minute stage, `--offset-min 75`, LR stepped down below Stage 3's `3.5e-5`, saving `cosmic_v07_4b_omni_100m.ccosmic` + `cosmic_v07_4b_omni_100m_cb4.ccosmic-cb`, launched as a detached Scheduled Task, with 60-second ETA updates (see `AGENTS.md` → *Resuming Checkpoints & Staged Training*). Copy `run_v07_4b_s3.bat` on `gpupc` as the template.
> - **Main thing to fix:** prompt adherence. At `75m` the code it writes is valid and runs, but it answers the wrong prompt (cube prompt → pendulum, JS prompt → Python `transpose`, tallest → `Kate`).
> - **If confused about where the model stands or what "working" looks like, go to [`demos/v07_75m/`](demos/v07_75m/) first:** `samples_raw.txt` (the exact 7 live completions from `75m`), `sample6_pendulum.js` + `index.html` (verbatim generated Three.js running in the browser, zero console errors), and `sample4_transpose.py`. Rerun the same `--infer` tests on the new checkpoint and compare against these.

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
