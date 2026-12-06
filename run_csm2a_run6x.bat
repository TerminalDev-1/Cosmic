@echo off
REM CSM2A-1.5B run 6 Extended (30 min, post-training; the run 6 redo without the unlit outline lines that looped): resume CSM2A-1.5B-2026-12-05-2224 (run 5) on corpus csm2a_v6
REM (build_csm2a_v6.py: new Three.js ~59% = polished look, kind-contrast groups, rare kinds with many phrasings, module +
REM HTML page format pairs, animation-heavy minimal pairs, drills; replay ~41% = Python, English, csm2a_v5 Three.js,
REM csm2a_v1 general). --attr-weight 4 (run 4-5: 3) to push the colour / count / shape tokens the code must copy from the
REM plan. Gentler schedule after run 5's running val crept up at a 4e-5 peak: peak LR 2.5e-5 held only for the first 40%
REM (--decay-frac 0.6), running eval on 48 examples. One save at the end (no milestone).
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume CSM2A-1.5B-2026-12-05-2224.ccosmic --lr 2.5e-5 --decay-frac 0.6 --eval-running 48 --attr-weight 4 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_r6x_stepstats.csv --save csm2a_1p5b_r6x_30m.ccosmic --export-cb csm2a_1p5b_r6x_30m_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v6_train.txt ..\data\csm2a_v6_val.txt 1800 > train_csm2a_r6x.log 2>&1
echo DONE> csm2a_r6x_done.txt
