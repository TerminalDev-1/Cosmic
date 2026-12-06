@echo off
REM Long-cap fast Three.js bench (1800 tokens, Cosmic Inference Engine) for checkpoint %1 (tag %2). Logs: csm2a_benchlong_%2.log
cd /d C:\Users\User\smol_exp\cosmic_dev
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume ..\cosmic\%1 --infer --batch 1 --seq 2560 --max-tokens 1800 --temp 0.25 --prompts-file ..\cosmic\bench_threejs_v1_fast_prompts.txt ..\data\csm2a_v1_train.txt ..\data\csm2a_v1_val.txt 1 > ..\cosmic\csm2a_benchlong_%2.log 2>&1
cd /d C:\Users\User\smol_exp\cosmic
