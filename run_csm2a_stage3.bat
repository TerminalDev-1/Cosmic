@echo off
REM CSM2A-1.5B Stage 3 (30 min): resume Stage 2 (CSM2A-1.5B-2026-12-05-1904) on corpus csm2a_v3
REM (build_csm2a_v3.py: new Three.js modules 40%, complete Three.js HTML pages 40%, csm2a_v1 + v2 replay 20%).
REM --seq 2048 --batch 4 (HTML pages are 1.2k-2k tokens), 32,768 tokens per optimizer step, stepped-down peak LR 7e-5
REM (Stage 2: 1e-4), WSD schedule, per-step stats. One save at the end only (saves stall training ~2.5 min each).
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume CSM2A-1.5B-2026-12-05-1904.ccosmic --lr 7.0e-5 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_s3_stepstats.csv --save csm2a_1p5b_s3_30m.ccosmic --export-cb csm2a_1p5b_s3_30m_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v3_train.txt ..\data\csm2a_v3_val.txt 1800 > train_csm2a_s3.log 2>&1
echo DONE> csm2a_s3_done.txt
