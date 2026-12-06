@echo off
REM Run 7 stage 5 (30 min, post-training): resume csm2a_1p5b_r7s4.ccosmic on corpus csm2a_v7e.
REM Talmeez's brief: make it the best checkpoint, fix what stages 1-4 lost (Python, English, stories that ignore names),
REM better Three.js, cut the looping. Corpus: ~47% new Three.js (verified, marked), ~53% replay with more Python and English.
REM Peak LR 1.0e-5 (same as stage 4), WSD, --attr-weight 4. One save at the end, then QA (live, long bench, shuffle) and HTML/Python/English QA.
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume csm2a_1p5b_r7s4.ccosmic --lr 1.0e-5 --decay-frac 0.6 --eval-running 48 --attr-weight 4 --accum 4 --aligned --pack --batch 4 --seq 2048 --eval-examples 256 --step-stats csm2a_r7s5_stepstats.csv --save csm2a_1p5b_r7s5.ccosmic --export-cb csm2a_1p5b_r7s5_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v7e_train.txt ..\data\csm2a_v7e_val.txt 1800 > train_csm2a_r7s5.log 2>&1
echo DONE> csm2a_r7s5_done.txt
call run_csm2a_qa.bat csm2a_1p5b_r7s5.ccosmic r7s5
cd /d C:\Users\User\smol_exp\cosmic
call run_csm2a_qa_v2.bat csm2a_1p5b_r7s5.ccosmic r7s5
cd /d C:\Users\User\smol_exp\cosmic
echo DONE> csm2a_r7s5_qa_done.txt
