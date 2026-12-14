# `MODELS.md` — Cosmic Model & Checkpoint Registry

> **Maintainer & Copyright:** © 2026 Talmeez Ahmad (Apache-2.0)  
> **Active Architecture:** **`Cosmic Transformer`** — Pure Rust + Native CUDA (Zero PyTorch, **Real Full `T × T` Multi-Head Latent Attention**, Looped Core `K=3`, 128-tok Chunked Draft LM-Head, Sparse MoE, **100% Pure-VRAM Zero-Pinned-RAM Zero-`G_acc` Engine**; `knowledge.rs` permanently deleted).  
> **Rule:** Newest active row at the top of **Active Models** is the default resume target unless Talmeez explicitly specifies another checkpoint. All pre-Transformer zero-attention models (`v0.1` → `v0.7`) are tagged **`[Legacy]`**.

---

## Active Models (`Cosmic Transformer`)

| Model | Architecture | Unique / Active / Effective Params | Latest Checkpoint (`gpupc`) | Step | Corpus & Val BPC | Peak VRAM | Status |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **`Cosmic Transformer 1.7B` (`75m`)** | Pure Rust + CUDA, Full `T × T` BF16-TC MLA + Looped Core (`K=3`, `L=14`) + 128-tok Chunked Draft LM-Head + Sparse MoE (`18E/Top-2`) + 100% Pure-VRAM Zero-`G_acc` Engine | `1.69B` / `250.08M` / `5.03B` | `cosmic_tf_1_7b_75m.ctrans` (`1.93 GB`, `CTR2`) · [`VoidOSS/Cosmic-Transformer-1.7B`](https://huggingface.co/VoidOSS/Cosmic-Transformer-1.7B) | `459` (`7.52M` toks) | `cosmic_tf_sota_v1` (**`0.4663`** BPC, `val_loss=0.6173`) | `3.26 GB` (`0.0 MB` Pinned RAM) | **Active Default Resume Target** (`1A 25m` `1.9485` → `1B 50m` `0.8345` → `2A 75m` `0.4663`, valid JSON `<tool_call>` + Three.js `<think>`, `past_diff=0.00e0`, `doc_leak=0.00e0`) |

---

## Legacy Zero-Attention Models (`Cosmic v0.7 [Legacy]`)

| Model | Architecture | Total / Active Params | Latest Checkpoint (`gpupc`) | Step | Corpus & Val BPC | 4-Bit Export (`RMSE` / BPC) | Peak VRAM | Status |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- | :---: | :--- |
| **`Cosmic v0.7 (4.13B) [Legacy]`** | Sparse MoE `24E/Top-2`, Hybrid `BF16` Trunk + `Block-64 INT8-SR` Experts + Pinned-RAM `Cosmic Opt v4`, `ScopedAttention v2`, fixed `knowledge.rs` induction lookup, `<\|eot\|>`, `--aligned` | `4.13B` / `499.41M` | `cosmic_v07_4b_omni_225m.ccosmic` (`8.82 GB`, `CSK7`) | `1646` | `cosmic_omni_v6` (`0.1422` flair val) | `cosmic_v07_4b_omni_225m_cb4.ccosmic-cb` (`3.85 GB`, `0.00127` / `0.1534`) | `5.84 GB` | **Archived `[Legacy]` (Zero-Attention Dead End, `2026-12-04`)** · Best legacy gen ckpt: [`VoidOSS/Cosmic-v0.7-4B-200-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-200-min) |

---

## Legacy Frozen / Alpha-Only Models (`Cosmic v0.6 [Legacy]`)

> **Status:** `Cosmic v0.6 [Legacy]` is **Archived / Frozen**. `cosmic_v06_1b_omni_190m.ccosmic` is the final checkpoint of `v0.6 [Legacy]`.

| Model | Architecture | Total / Active Params | Checkpoint | Step | Corpus & Val BPC | 4-Bit Export | Hugging Face | Status |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **`Cosmic-Alpha-v0.6-1B-190-min [Legacy]`** | Sparse MoE `8E/Top-2`, `BF16-SR` + `Cosmic Opt v4`, `BPE-6144` | `980.63M` / `320.03M` | `cosmic_v06_1b_omni_190m.ccosmic` (`2.86 GB`, `CSM6`) | `3,202` | `cosmic_omni_v3` (`0.6979`) | `cosmic_v06_1b_omni_190m_cb4.ccosmic-cb` (`935.2 MB`, `0.7023`) | [`VoidOSS/Cosmic-Alpha-v0.6-1B-190-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B-190-min) | **Archived `[Legacy]` Final `v0.6` Checkpoint** |
| **`Cosmic-Alpha-v0.6-1B-140-min [Legacy]`** | Sparse MoE `8E/Top-2`, `BF16-SR` + `Cosmic Opt v4`, `BPE-6144` | `980.63M` / `320.03M` | `cosmic_v06_1b_omni_140m.ccosmic` (`2.86 GB`, `CSM6`) | `2,348` | `cosmic_omni_v2` (`0.6348`) | `cosmic_v06_1b_omni_140m_cb4.ccosmic-cb` (`935.2 MB`, `0.6372`) | [`VoidOSS/Cosmic-Alpha-v0.6-1B-140-min`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B-140-min) | **Archived `[Legacy]`** (beat `Gemma-3-1B` in live Three.js cube test) |
| **`Cosmic-Alpha-v0.6-1B (90m) [Legacy]`** | Sparse MoE `8E/Top-2`, `BF16-SR` + `Cosmic Opt v4`, `BPE-6144` | `980.63M` / `320.03M` | `cosmic_v06_1b_omni_90m.ccosmic` (`2.86 GB`, `CSM6`) | `1,494` | `cosmic_omni` (`0.8410`) | `cosmic_v06_1b_omni_90m_cb4.ccosmic-cb` (`935.2 MB`) | [`VoidOSS/Cosmic-Alpha-v0.6-1B`](https://huggingface.co/VoidOSS/Cosmic-Alpha-v0.6-1B) | **Archived `[Legacy]`** |

---

## Earlier Research Milestones (`Cosmic v0.1` → `v0.5 [Legacy]`)

| Model | Architecture | Params | Corpus & Val BPC | VRAM | Hugging Face | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **`Cosmic-v0.5-50M-FineWebEdu [Legacy]`** | Dense `BF16-SR` + `V-Opt v3`, `BPE-2048` | `53.43M` | `FineWeb-Edu` (`1.5698` in 15m) | `2.24 GB` | [`VoidOSS/Cosmic-v0.5-50M-FineWebEdu`](https://huggingface.co/VoidOSS/Cosmic-v0.5-50M-FineWebEdu) | Matched/beat PyTorch `FlashRoPE-TF` at equal tokens in `2.21×` less VRAM |
| **`Cosmic v0.5 [500M Dense] [Legacy]`** | Dense `BF16-SR` + `V-Opt v3`, `BPE-2048` | `501.81M` | `FineWeb-Edu` (`1.6115` in 1h) | `3.45 GB` | Local `gpupc` | Proved `500M` from-scratch VRAM headroom on 8 GB GPU |
| **`Cosmic v0.5 [1B Dense] [Legacy]`** | Dense `BF16-SR` + `V-Opt v3`, `BPE-2048` | `1.024B` | `FineWeb-Edu` (`3.38` in 30s) | `4.86 GB` | Local `gpupc` | First `1B` dense from-scratch run on 8 GB RTX 4060 Ti |
| **`Cosmic v0.3 [10M] [Legacy]`** | Dense `BF16` + `V-Opt v2`, char-level | `10.76M` | `TinyStories` (`0.8775` in 3m) | `3.96 GB` | Local `gpupc` | `1.37×` faster & `-0.0578 BPC` better than PyTorch `FlashRoPE-TF` |
| **`Cosmic v0.2 [0.38M CPU] [Legacy]`** | Pure-Rust 16-core CPU, zero GPU | `0.38M` | `TinyStories` (`1.7870` in 3m) | `0 GB` (CPU) | Local `gpupc` | `23.8K tok/s` pure CPU, `3.74M` surgical `knowledge.rs` recalls |
