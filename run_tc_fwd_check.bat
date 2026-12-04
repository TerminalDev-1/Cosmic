@echo off
REM Check for the forward-GEMM Tensor Core fix (CUBLAS_COMPUTE_32F_PEDANTIC -> CUBLAS_COMPUTE_32F).
REM   1. 200m eval parity on the fixed drill set (pedantic build scored 0.3430), with self-tests + causality QA.
REM   2. 50M dense loss-parity A/B, 150 s each, same seed/data: old build (..\cosmic_old\cosmic_gpu.dll) vs new.
REM   3. 4B training speed, 150 s from scratch at --batch 2 --seq 1024 --accum 4 (pedantic: ~1,080 tok/s).
cd /d C:\Users\User\smol_exp\cosmic
set EXE=C:\Users\User\smol_exp\cosmic\target\release\cosmic.exe
set V6=..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt
set A50=--gpu --bpe --vocab 6144 --preset 50m --aligned --batch 16 --seq 512 --eval-examples 256

%EXE% --gpu --bpe --vocab 6144 --preset 4b --aligned --batch 3 --seq 768 --resume cosmic_v07_4b_omni_200m.ccosmic ..\data\diag_drill_correct.txt ..\data\diag_drill_correct.txt 0 > tc_eval200m_new.log 2>&1

%EXE% %A50% %V6% 150 > tc_50m_new.log 2>&1
pushd ..\cosmic_old
%EXE% %A50% %V6% 150 > ..\cosmic\tc_50m_old.log 2>&1
popd

%EXE% --gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --batch 2 --seq 1024 --eval-examples 4 ..\data\cosmic_omni_v5_train.txt ..\data\cosmic_omni_v5_val.txt 150 > tc_4b_speed_new.log 2>&1
echo DONE> tc_done.txt
