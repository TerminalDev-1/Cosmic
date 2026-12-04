# Next Session — Cosmic v0.7 (`4.13B` Sparse MoE)

## Immediate Action When Talmeez Returns Tomorrow
- **Launch Stage 6 (`125m → 150m`, `--aligned`)** on `gpupc` (`C:\Users\User\smol_exp\cosmic`):
  - **Resume from:** `cosmic_v07_4b_omni_125m.ccosmic` (`step = 927`, aligned `t=0` `val_BPC = 0.6663`, 4-bit `0.6694`, `5.78 GB` peak VRAM).
  - **Save to:** `cosmic_v07_4b_omni_150m.ccosmic` + 4-bit export `cosmic_v07_4b_omni_150m_cb4.ccosmic-cb`.
  - **Mode:** `--aligned` (`--accum 4`, `1500s` / 25-min stage, detached Windows Scheduled Task, 60-second ETA updates).
  - **LR note:** Stage 5 (`--lr 1.0e-5 --offset-min 100`) ran the cooldown tail `7.6e-6 → 1.0e-6` with zero spikes; for Stage 6 (`--offset-min 125`), use `--lr 1.0e-5` (or `8.0e-6`) with `--aligned` to keep pushing within-domain prompt precision (exact digits, function names, and geometry).
  - **Corpus:** `..\data\cosmic_omni_v4_train.txt` / `..\data\cosmic_omni_v4_val.txt` (`cosmic_bpe_6144.cbpe`, 100% pure from-scratch, zero `FineWeb-Edu`, zero `DeepSeek`, zero distillation).
  - **New since `2026-12-04` (engine bug-fix pass, see `AGENTS.md`):** the `gpupc` binary now includes the fixed `knowledge.rs` lookup, optimizer and backward fixes. Ask Talmeez which lookup Stage 6 should use before launching:
    - **Default (no extra flag):** the `125m` checkpoint auto-loads with the legacy lookup it was trained with (reproduces `0.6663` exactly), and Stage 6 still gets the optimizer + backward fixes.
    - **`--kn-upgrade`:** switches to the fixed lookup (`100%` vs `1.56%` needle recall on the real engine). Starts around `1.38` BPC with no retraining and must train back down.

## Where We Left Off
- **Latest checkpoint on `gpupc`:** `cosmic_v07_4b_omni_125m.ccosmic` (`step = 927`, `val_BPC = 0.6663`).
- **Latest Hugging Face release:** [`VoidOSS/Cosmic-v0.7-4B-100-min`](https://huggingface.co/VoidOSS/Cosmic-v0.7-4B-100-min) (`125m` not yet published).
- **Latest demos & comparison:** `demos/v07_125m/` (including `samples_raw.txt`, `index.html`, and `screenshot.png`).
