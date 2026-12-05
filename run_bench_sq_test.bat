@echo off
REM Short benchmarks of the SQ-trained test checkpoint (cosmic_v07_4b_sq_test_2026-12-05-1326.ccosmic), all with --sq --opt4 (without --opt4, SQ masters + INT8 momentum need ~7.9 GB pinned RAM and the allocation fails on gpupc):
REM   1. fast held-out Three.js benchmark (10 prompts, temp 0.25, 700-token cap) - same setup as bench_fast_200m.log
REM   2. prompt-shuffle diagnostic on the 74 fixed drill examples (correct vs deranged prompts, eval only)
cd /d C:\Users\User\smol_exp\cosmic
set CK=cosmic_v07_4b_sq_test_2026-12-05-1326.ccosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --sq --opt4 --infer --batch 1 --seq 1024 --max-tokens 700 --resume %CK% --prompts-file bench_threejs_v1_fast_prompts.txt ..\data\cosmic_omni_v5_train.txt ..\data\cosmic_omni_v5_val.txt 1 > bench_fast_sqtest.log 2>&1
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --sq --opt4 --aligned --batch 3 --seq 768 --eval-examples 0 --resume %CK% ..\data\diag_drill_correct.txt ..\data\diag_drill_correct.txt 0 > diag_sqtest_drill_correct.log 2>&1
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --sq --opt4 --aligned --batch 3 --seq 768 --eval-examples 0 --resume %CK% ..\data\diag_drill_shuffled.txt ..\data\diag_drill_shuffled.txt 0 > diag_sqtest_drill_shuffled.log 2>&1
echo DONE> bench_sqtest_done.txt
