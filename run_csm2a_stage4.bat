@echo off
REM CSM2A-1.5B Stage 4 (40 min): resume Stage 3 (CSM2A-1.5B-2026-12-05-2014) on corpus csm2a_v4
REM (build_csm2a_v4.py: new Three.js 55% = modules, complete HTML pages, minimal pairs, requirement drills;
REM replay 45% = Python, English, csm2a_v3 Three.js, csm2a_v1 general). --attr-weight 3: gradients on the marked
REM attribute tokens (colour hex / name, shape, geometry, material, count) count 3x; the logged loss stays unweighted.
REM --seq 2048 --batch 4, 32,768 tokens per optimizer step, peak LR 5e-5 (Stage 3: 7e-5), WSD, per-step stats.
REM One milestone at 20 min, final save at 40 min (saves stall training ~2.5 min each).
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume CSM2A-1.5B-2026-12-05-2014.ccosmic --lr 5.0e-5 --attr-weight 3 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_s4_stepstats.csv --save-at 20 --save-prefix csm2a_1p5b_s4 --save csm2a_1p5b_s4_40m.ccosmic --export-cb csm2a_1p5b_s4_40m_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v4_train.txt ..\data\csm2a_v4_val.txt 2400 > train_csm2a_s4.log 2>&1
echo DONE> csm2a_s4_done.txt
