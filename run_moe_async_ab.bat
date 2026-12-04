@echo off
REM Step 3, MoE host syncs: async routing (default) vs the old blocking round trips (--no-moe-async).
REM   1. 200m eval parity on the fixed drill set (0.3430 before), both modes, with self-tests + causality QA.
REM   2. 4B MoE from scratch, --aligned --pack --batch 2 --seq 1024 --accum 4, cosmic_omni_v5, 150 s each: old vs async.
REM   3. Nsight Systems profile of the 4B with async routing.
cd /d C:\Users\User\smol_exp\cosmic
set V5=..\data\cosmic_omni_v5_train.txt ..\data\cosmic_omni_v5_val.txt
set A4B=--gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --pack --batch 2 --seq 1024 --eval-examples 64
set E200=--gpu --bpe --vocab 6144 --preset 4b --aligned --batch 3 --seq 768 --resume cosmic_v07_4b_omni_200m.ccosmic ..\data\diag_drill_correct.txt ..\data\diag_drill_correct.txt 0

.\target\release\cosmic.exe %E200% > moe_eval_async.log 2>&1
.\target\release\cosmic.exe --no-moe-async %E200% > moe_eval_old.log 2>&1
.\target\release\cosmic.exe %A4B% --no-moe-async %V5% 150 > moe_4b_old.log 2>&1
.\target\release\cosmic.exe %A4B% %V5% 150 > moe_4b_async.log 2>&1
"C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.5.1\target-windows-x64\nsys.exe" profile -t cuda,cublas --sample=none --cpuctxsw=none --force-overwrite=true -o prof\v2_4b_moe_async .\target\release\cosmic.exe %A4B% --eval-examples 4 %V5% 150 > prof\v2_4b_moe_async.log 2>&1
"C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.5.1\target-windows-x64\nsys.exe" export --type sqlite --force-overwrite true -o prof\v2_4b_moe_async.sqlite prof\v2_4b_moe_async.nsys-rep > nul 2>&1
python prof\profile_breakdown.py prof\v2_4b_moe_async.sqlite prof\v2_4b_moe_async.json > prof\v2_4b_moe_async_breakdown.txt 2>&1
echo DONE> moe_done.txt
