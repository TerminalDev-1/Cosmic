@echo off
REM CSM2A-1.5B Stage 1 rerun with the 2026-12-05 spike fixes: optimizer (zero-token experts still step on the first /
REM last micro-step; v accumulated over all micro-steps) + routing (expert balance bias, gamma 0.01; router LR 0.1x).
REM Same command, data and 60-min WSD schedule as the original Stage 1 (which spiked at ~24.5 and ~49.6 min),
REM with --step-stats so routing / update health is logged every step.
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --accum 4 --aligned --pack --batch 8 --seq 1024 --eval-examples 256 --step-stats csm2a_s1fix_stepstats.csv --save-prefix csm2a_1p5b_s1fix --save-at 25,50 --save csm2a_1p5b_s1fix_60m.ccosmic --export-cb csm2a_1p5b_s1fix_60m_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v1_train.txt ..\data\csm2a_v1_val.txt 3600 > train_csm2a_s1fix.log 2>&1
echo DONE> csm2a_s1fix_done.txt
