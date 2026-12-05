@echo off
REM Spike hunt: CSM2A-1.5B Stage 1 config (60-min WSD schedule) with --step-stats (one CSV line per optimizer step:
REM per tensor group max update RMS / lr and gradient RMS, lm-head / router logit absmax, expert load). No saves.
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --accum 4 --aligned --pack --batch 8 --seq 1024 --eval-examples 256 --step-stats csm2a_stepstats.csv ..\data\csm2a_v1_train.txt ..\data\csm2a_v1_val.txt 3600 > train_csm2a_stepstats.log 2>&1
echo DONE> csm2a_stepstats_done.txt
