@echo off
REM Cosmic v0.7 4.13B - Stage 7 (150m -> 200m, 50 min) on cosmic_omni_v5. Resumes the CSK7 150m checkpoint (fixed lookup).
REM WSD schedule: 5%% warmup, flat to 70%%, cosine decay; stepped-down peak LR 2.0e-5.
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --batch 2 --seq 1024 --lr 2.0e-5 --resume cosmic_v07_4b_omni_150m.ccosmic --save cosmic_v07_4b_omni_200m.ccosmic --export-cb cosmic_v07_4b_omni_200m_cb4.ccosmic-cb --cb-bits 4 ..\data\cosmic_omni_v5_train.txt ..\data\cosmic_omni_v5_val.txt 3000 > train_v07_4b_stage7.log 2>&1
