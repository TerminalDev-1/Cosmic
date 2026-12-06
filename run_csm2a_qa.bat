@echo off
REM CSM2A-1.5B post-run QA for checkpoint %1 (tag %2), on the Cosmic Inference Engine (--infer is the stateful decoder now):
REM   1. live --infer on csm2a_live_prompts.txt (identity, story, facts, Python, JS, math, Three.js), temp 0.25
REM   2. fast held-out Three.js benchmark (10 prompts, temp 0.25, 1800-token cap since run 7 stage 3: 700 cut off module answers), scored on the laptop
REM   3. prompt-shuffle diagnostic on the 74 fixed drills (correct vs deranged prompts, eval only)
REM Runs from smol_exp\cosmic_dev (new exe + DLL); checkpoints, prompts and logs stay in smol_exp\cosmic.
cd /d C:\Users\User\smol_exp\cosmic_dev
set C=..\cosmic
set A=--gpu --bpe --vocab 6144 --preset 1.5b --resume %C%\%1
.\target\release\cosmic.exe %A% --infer --batch 1 --seq 1024 --max-tokens 400 --temp 0.25 --prompts-file %C%\csm2a_live_prompts.txt ..\data\csm2a_v1_train.txt ..\data\csm2a_v1_val.txt 1 > %C%\csm2a_live_%2.log 2>&1
.\target\release\cosmic.exe %A% --infer --batch 1 --seq 2560 --max-tokens 1800 --temp 0.25 --prompts-file %C%\bench_threejs_v1_fast_prompts.txt ..\data\csm2a_v1_train.txt ..\data\csm2a_v1_val.txt 1 > %C%\csm2a_bench_fast_%2.log 2>&1
.\target\release\cosmic.exe %A% --aligned --batch 3 --seq 768 --eval-examples 0 ..\data\diag_drill_correct.txt ..\data\diag_drill_correct.txt 0 > %C%\csm2a_diag_correct_%2.log 2>&1
.\target\release\cosmic.exe %A% --aligned --batch 3 --seq 768 --eval-examples 0 ..\data\diag_drill_shuffled.txt ..\data\diag_drill_shuffled.txt 0 > %C%\csm2a_diag_shuffled_%2.log 2>&1
echo DONE> %C%\csm2a_qa_%2_done.txt
cd /d C:\Users\User\smol_exp\cosmic
