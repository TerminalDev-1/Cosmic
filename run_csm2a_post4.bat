@echo off
REM CSM2A-1.5B post-training run 4 (30 min; was "Stage 5"): resume CSM2A-1.5B-2026-12-05-2130 (post-training run 3)
REM on corpus csm2a_v5 (build_csm2a_v5.py: new Three.js ~58% = rare task kinds oversampled with new phrasings,
REM module + HTML page format pairs, animation-heavy minimal pairs, drills; replay ~42% = Python, English,
REM csm2a_v4 Three.js, csm2a_v1 general). --attr-weight 3 (markers now also cover animation, compound kind, particle
REM count, code-fence format). Peak LR 4e-5 (run 3: 5e-5), WSD, per-step stats, one save at the end (no milestone).
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume CSM2A-1.5B-2026-12-05-2130.ccosmic --lr 4.0e-5 --attr-weight 3 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_p4_stepstats.csv --save csm2a_1p5b_p4_30m.ccosmic --export-cb csm2a_1p5b_p4_30m_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v5_train.txt ..\data\csm2a_v5_val.txt 1800 > train_csm2a_p4.log 2>&1
echo DONE> csm2a_p4_done.txt
