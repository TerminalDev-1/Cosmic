@echo off
REM Run 7 stage 6 (15 min): resume stage 5 (final checkpoint 2026-12-06-1731) on csm2a_v7f, more general text, peak LR 8e-6.




cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume csm2a_1p5b_r7s5.ccosmic --lr 8.0e-6 --decay-frac 0.6 --eval-running 48 --attr-weight 4 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_r7s6_stepstats.csv --save csm2a_1p5b_r7s6.ccosmic --export-cb csm2a_1p5b_r7s6_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v7f_train.txt ..\data\csm2a_v7f_val.txt 900 > train_csm2a_r7s6.log 2>&1
echo DONE> csm2a_r7s6_done.txt
call run_csm2a_qa.bat csm2a_1p5b_r7s6.ccosmic r7s6
cd /d C:\Users\User\smol_exp\cosmic
call run_csm2a_qa_v2.bat csm2a_1p5b_r7s6.ccosmic r7s6
cd /d C:\Users\User\smol_exp\cosmic
echo DONE> csm2a_r7s6_qa_done.txt
