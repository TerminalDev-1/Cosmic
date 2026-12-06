@echo off
REM Live prompts with the engine's repetition penalty (generated tokens only): %1 = checkpoint, %2 = tag, %3 = penalty
cd /d C:\Users\User\smol_exp\cosmic_dev
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume ..\cosmic\%1 --infer --rep-penalty %3 --batch 1 --seq 1024 --max-tokens 400 --temp 0.25 --prompts-file ..\cosmic\csm2a_live_prompts.txt ..\data\csm2a_v1_train.txt ..\data\csm2a_v1_val.txt 1 > ..\cosmic\csm2a_live_%2_gen%3.log 2>&1
cd /d C:\Users\User\smol_exp\cosmic
