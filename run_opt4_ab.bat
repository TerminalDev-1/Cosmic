@echo off
REM 4-bit momentum A/B (--opt4, step 2b), equal wall time, same seed and data, all with --pack and the overlapped optimizer:
REM   50M dense, pinned-RAM optimizer (--pinned-opt), cosmic_omni_v6, from scratch, 300 s: INT8 momentum vs 4-bit
REM   4B MoE resumed from cosmic_v07_4b_omni_200m.ccosmic, --aligned --batch 2 --seq 1024 --accum 4, cosmic_omni_v6, 600 s:
REM     INT8 vs 4-bit (test runs only, no checkpoint saved; v0.7 stays paused)
REM Then a fresh Nsight Systems profile of the 4B with 4-bit momentum.
cd /d C:\Users\User\smol_exp\cosmic
set V6=..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt
set A50=--gpu --bpe --vocab 6144 --preset 50m --pinned-opt --aligned --pack --batch 16 --seq 512 --eval-examples 256
set A4B=--gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --pack --batch 2 --seq 1024 --eval-examples 256 --resume cosmic_v07_4b_omni_200m.ccosmic

.\target\release\cosmic.exe %A50% %V6% 300 > opt4_50m_m8.log 2>&1
.\target\release\cosmic.exe %A50% --opt4 %V6% 300 > opt4_50m_m4.log 2>&1
.\target\release\cosmic.exe %A4B% %V6% 600 > opt4_4b_m8.log 2>&1
.\target\release\cosmic.exe %A4B% --opt4 %V6% 600 > opt4_4b_m4.log 2>&1
"C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.5.1\target-windows-x64\nsys.exe" profile -t cuda,cublas --sample=none --cpuctxsw=none --force-overwrite=true -o prof\v2_4b_opt4 .\target\release\cosmic.exe %A4B% --opt4 --eval-examples 4 %V6% 150 > prof\v2_4b_opt4.log 2>&1
"C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.5.1\target-windows-x64\nsys.exe" export --type sqlite --force-overwrite true -o prof\v2_4b_opt4.sqlite prof\v2_4b_opt4.nsys-rep > nul 2>&1
python prof\profile_breakdown.py prof\v2_4b_opt4.sqlite prof\v2_4b_opt4.json > prof\v2_4b_opt4_breakdown.txt 2>&1
echo DONE> opt4_done.txt
