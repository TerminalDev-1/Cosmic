@echo off
REM Stage 1 rerun with the 2026-12-05 optimizer spike fixes (zero-token experts still step on first/last micro;
REM v accumulated over all micro-steps). Exact CSM2A-1.5B Stage 1 command (same seed, data, 60-min WSD schedule),
REM so it is also the A/B: the original Stage 1 spiked at ~24.5 min (val 0.67 -> 2.77) and ~49.6 min (0.57 -> 1.49).
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --accum 4 --aligned --pack --batch 8 --seq 1024 --eval-examples 256 --save-prefix csm2a_1p5b_s1fix --save-at 25,50 --save csm2a_1p5b_s1fix_60m.ccosmic --export-cb csm2a_1p5b_s1fix_60m_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v1_train.txt ..\data\csm2a_v1_val.txt 3600 > train_csm2a_spikecheck.log 2>&1
echo DONE> csm2a_spikecheck_done.txt
