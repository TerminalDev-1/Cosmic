@echo off
REM Cosmic v0.7 4.13B - Stage 8 (200m -> 225m, 25 min) on cosmic_omni_v6 (prompt-binding drills + minimal pairs
REM + verified Three.js + 20%% replay). Resumes the CSK7 200m checkpoint. 768-token windows, 3 examples per micro-batch.
REM WSD schedule: 5%% warmup, flat to 70%%, cosine decay; peak LR 2.0e-5.
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --batch 3 --seq 768 --lr 2.0e-5 --resume cosmic_v07_4b_omni_200m.ccosmic --save cosmic_v07_4b_omni_225m.ccosmic --export-cb cosmic_v07_4b_omni_225m_cb4.ccosmic-cb --cb-bits 4 ..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt 1500 > train_v07_4b_stage8.log 2>&1
