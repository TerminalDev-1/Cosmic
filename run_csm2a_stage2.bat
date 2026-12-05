@echo off
REM CSM2A-1.5B Stage 2 (25 min): resume Stage 1 (CSM2A-1.5B-2026-12-05-1821) on corpus csm2a_v2
REM (build_csm2a_v2.py: new Three.js 33%, complete HTML pages 18%, Python 16%, English 13%, csm2a_v1 replay 20%).
REM --seq 2048 --batch 4: complete HTML pages are 1.2k-2k tokens; same 32,768 tokens per optimizer step as Stage 1.
REM Stepped-down peak LR 1.0e-4 (Stage 1 peak 2.3e-4), WSD schedule, milestones every 5 min, per-step stats.
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume CSM2A-1.5B-2026-12-05-1821.ccosmic --lr 1.0e-4 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_s2_stepstats.csv --save-prefix csm2a_1p5b_s2 --save-at 5,10,15,20 --save csm2a_1p5b_s2_25m.ccosmic --export-cb csm2a_1p5b_s2_25m_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v2_train.txt ..\data\csm2a_v2_val.txt 1500 > train_csm2a_s2.log 2>&1
echo DONE> csm2a_s2_done.txt
