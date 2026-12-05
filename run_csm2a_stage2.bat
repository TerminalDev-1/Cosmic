@echo off
REM CSM2A-1.5B Stage 2 (25 min): resume Stage 1 (CSM2A-1.5B-2026-12-05-1821) on corpus csm2a_v2
REM (build_csm2a_v2.py: new Three.js 33%, complete HTML pages 18%, Python 16%, English 13%, csm2a_v1 replay 20%).
REM --seq 2048 --batch 4: complete HTML pages are 1.2k-2k tokens; same 32,768 tokens per optimizer step as Stage 1.
REM Stepped-down peak LR 1.0e-4 (Stage 1 peak 2.3e-4), WSD schedule, per-step stats.
REM Part 1 ran 0-5 min with milestones every 5 min; each 3.2 GB save + 4-bit export stalled training ~2.5 min, so
REM (Talmeez, 2026-12-05) checkpoints are now only every 20-25 min. Part 2 resumes the 5-min milestone with
REM --offset-min 5 so the LR schedule continues, and saves only at the end (25 min).
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume csm2a_1p5b_s2_5m.ccosmic --offset-min 5 --lr 1.0e-4 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_s2b_stepstats.csv --save csm2a_1p5b_s2_25m.ccosmic --export-cb csm2a_1p5b_s2_25m_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v2_train.txt ..\data\csm2a_v2_val.txt 1200 > train_csm2a_s2b.log 2>&1
echo DONE> csm2a_s2_done.txt
