@echo off
REM Run 7 stages 2-4 (stage 1 = csm2a_1p5b_r7s1 is done; the first chain died after stage 1 because the QA script left the folder). Plan: run_csm2a_run7.bat
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume csm2a_1p5b_r7s1.ccosmic --lr 2.0e-5 --decay-frac 0.6 --eval-running 48 --attr-weight 4 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_r7s2_stepstats.csv --save csm2a_1p5b_r7s2.ccosmic --export-cb csm2a_1p5b_r7s2_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v7b_train.txt ..\data\csm2a_v7a_val.txt 1800 > train_csm2a_r7s2.log 2>&1
echo DONE> csm2a_r7s2_done.txt
call run_csm2a_qa.bat csm2a_1p5b_r7s2.ccosmic r7s2
cd /d C:\Users\User\smol_exp\cosmic
echo DONE> csm2a_r7s2_qa_done.txt
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume csm2a_1p5b_r7s2.ccosmic --lr 1.5e-5 --decay-frac 0.6 --eval-running 48 --attr-weight 4 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_r7s3_stepstats.csv --save csm2a_1p5b_r7s3.ccosmic --export-cb csm2a_1p5b_r7s3_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v7c_train.txt ..\data\csm2a_v7a_val.txt 1800 > train_csm2a_r7s3.log 2>&1
echo DONE> csm2a_r7s3_done.txt
call run_csm2a_qa.bat csm2a_1p5b_r7s3.ccosmic r7s3
cd /d C:\Users\User\smol_exp\cosmic
echo DONE> csm2a_r7s3_qa_done.txt
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume csm2a_1p5b_r7s3.ccosmic --lr 1.0e-5 --decay-frac 0.6 --eval-running 48 --attr-weight 4 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_r7s4_stepstats.csv --save csm2a_1p5b_r7s4.ccosmic --export-cb csm2a_1p5b_r7s4_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v7d_train.txt ..\data\csm2a_v7a_val.txt 1800 > train_csm2a_r7s4.log 2>&1
echo DONE> csm2a_r7s4_done.txt
call run_csm2a_qa.bat csm2a_1p5b_r7s4.ccosmic r7s4
cd /d C:\Users\User\smol_exp\cosmic
echo DONE> csm2a_r7s4_qa_done.txt
