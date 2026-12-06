@echo off
REM CSM2A-1.5B run 7 = the 2-hour run, 4 stages of 30 min from CSM2A-1.5B-2026-12-05-2224 (run 5), each stage on its own
REM fresh corpus csm2a_v7a..d (build_csm2a_v6.py --name, tools/gen_csm2a_v6.py --name, shaded style, no outlines, ~41% replay),
REM peak LR stepped down 2.5e-5 / 2.0e-5 / 1.5e-5 / 1.0e-5, WSD with --decay-frac 0.6, --attr-weight 4. One common val set
REM (csm2a_v7a_val) so stage numbers compare. A quick QA (live prompts, fast bench, prompt-shuffle diagnostic) runs after
REM every stage; stop the chain if a stage regresses.
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume CSM2A-1.5B-2026-12-05-2224.ccosmic --lr 2.5e-5 --decay-frac 0.6 --eval-running 48 --attr-weight 4 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_r7s1_stepstats.csv --save csm2a_1p5b_r7s1.ccosmic --export-cb csm2a_1p5b_r7s1_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v7a_train.txt ..\data\csm2a_v7a_val.txt 1800 > train_csm2a_r7s1.log 2>&1
echo DONE> csm2a_r7s1_done.txt
call run_csm2a_qa.bat csm2a_1p5b_r7s1.ccosmic r7s1
echo DONE> csm2a_r7s1_qa_done.txt
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume csm2a_1p5b_r7s1.ccosmic --lr 2.0e-5 --decay-frac 0.6 --eval-running 48 --attr-weight 4 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_r7s2_stepstats.csv --save csm2a_1p5b_r7s2.ccosmic --export-cb csm2a_1p5b_r7s2_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v7b_train.txt ..\data\csm2a_v7a_val.txt 1800 > train_csm2a_r7s2.log 2>&1
echo DONE> csm2a_r7s2_done.txt
call run_csm2a_qa.bat csm2a_1p5b_r7s2.ccosmic r7s2
echo DONE> csm2a_r7s2_qa_done.txt
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume csm2a_1p5b_r7s2.ccosmic --lr 1.5e-5 --decay-frac 0.6 --eval-running 48 --attr-weight 4 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_r7s3_stepstats.csv --save csm2a_1p5b_r7s3.ccosmic --export-cb csm2a_1p5b_r7s3_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v7c_train.txt ..\data\csm2a_v7a_val.txt 1800 > train_csm2a_r7s3.log 2>&1
echo DONE> csm2a_r7s3_done.txt
call run_csm2a_qa.bat csm2a_1p5b_r7s3.ccosmic r7s3
echo DONE> csm2a_r7s3_qa_done.txt
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume csm2a_1p5b_r7s3.ccosmic --lr 1.0e-5 --decay-frac 0.6 --eval-running 48 --attr-weight 4 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_r7s4_stepstats.csv --save csm2a_1p5b_r7s4.ccosmic --export-cb csm2a_1p5b_r7s4_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v7d_train.txt ..\data\csm2a_v7a_val.txt 1800 > train_csm2a_r7s4.log 2>&1
echo DONE> csm2a_r7s4_done.txt
call run_csm2a_qa.bat csm2a_1p5b_r7s4.ccosmic r7s4
echo DONE> csm2a_r7s4_qa_done.txt
