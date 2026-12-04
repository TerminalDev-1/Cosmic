@echo off
REM Cosmic v0.7 4.13B - Stage 8 (200m -> 225m, 25 min of training in two phases) on cosmic_omni_v6.
REM Phase 8A (14 min): prompt-binding drills + minimal pairs + short v5 Three.js + 20%% replay, 768-token windows x 3.
REM Phase 8B (11 min): visual flair (GLSL shaders, physics pendulums, polished showcase scenes) + long v5 + 20%% replay,
REM                    2304-token windows x 1 (same tokens per micro-batch as 8A).
REM Each phase: WSD schedule (5%% warmup, flat to 70%%, cosine decay), peak LR 2.0e-5.
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --batch 3 --seq 768 --lr 2.0e-5 --resume cosmic_v07_4b_omni_200m.ccosmic --save cosmic_v07_4b_omni_stage8a.ccosmic ..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt 840 > train_v07_4b_stage8a.log 2>&1
if not exist cosmic_v07_4b_omni_stage8a.ccosmic exit /b 1
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --batch 1 --seq 2304 --lr 2.0e-5 --resume cosmic_v07_4b_omni_stage8a.ccosmic --save cosmic_v07_4b_omni_225m.ccosmic --export-cb cosmic_v07_4b_omni_225m_cb4.ccosmic-cb --cb-bits 4 ..\data\cosmic_omni_v6_flair_train.txt ..\data\cosmic_omni_v6_flair_val.txt 660 > train_v07_4b_stage8b.log 2>&1
