@echo off
REM Cosmic v0.7 4.13B - Stage 6 (125m -> 150m) on cosmic_omni_v5 (verified synthetic Three.js + v4 replay).
REM --kn-upgrade switches the 125m checkpoint to the fixed knowledge.rs induction lookup (saved as CSK7).
REM --batch 2 --seq 1024 = same tokens/step as the 4B default (4 x 512) but whole Three.js modules fit one window.
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --batch 2 --seq 1024 --kn-upgrade --lr 3.5e-5 --resume cosmic_v07_4b_omni_125m.ccosmic --save cosmic_v07_4b_omni_150m.ccosmic --export-cb cosmic_v07_4b_omni_150m_cb4.ccosmic-cb --cb-bits 4 ..\data\cosmic_omni_v5_train.txt ..\data\cosmic_omni_v5_val.txt 1500 > train_v07_4b_stage6.log 2>&1
