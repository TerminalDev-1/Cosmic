@echo off
REM Optimizer overlap A/B (step 2), equal wall time, same seed and data, from scratch, all with --pack:
REM   4B MoE  --aligned --batch 2 --seq 1024 --accum 4, cosmic_omni_v5, 150 s: serial (--no-opt-overlap) vs overlap
REM   50M dense with the pinned-RAM optimizer (--pinned-opt), cosmic_omni_v6, 150 s: serial vs overlap
REM Then a fresh Nsight Systems profile of the 4B with overlap on.
cd /d C:\Users\User\smol_exp\cosmic
set V6=..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt
set V5=..\data\cosmic_omni_v5_train.txt ..\data\cosmic_omni_v5_val.txt
set A4B=--gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --pack --batch 2 --seq 1024 --eval-examples 64
set A50=--gpu --bpe --vocab 6144 --preset 50m --pinned-opt --aligned --pack --batch 16 --seq 512 --eval-examples 256

.\target\release\cosmic.exe %A4B% --no-opt-overlap %V5% 150 > ovl_4b_serial.log 2>&1
.\target\release\cosmic.exe %A4B% %V5% 150 > ovl_4b_overlap.log 2>&1
.\target\release\cosmic.exe %A50% --no-opt-overlap %V6% 150 > ovl_50m_serial.log 2>&1
.\target\release\cosmic.exe %A50% %V6% 150 > ovl_50m_overlap.log 2>&1
"C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.5.1\target-windows-x64\nsys.exe" profile -t cuda,cublas --sample=none --cpuctxsw=none --force-overwrite=true -o prof\v2_4b_overlap .\target\release\cosmic.exe %A4B% %V5% 150 > prof\v2_4b_overlap.log 2>&1
"C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.5.1\target-windows-x64\nsys.exe" export --type sqlite --force-overwrite true -o prof\v2_4b_overlap.sqlite prof\v2_4b_overlap.nsys-rep > nul 2>&1
python prof\profile_breakdown.py prof\v2_4b_overlap.sqlite prof\v2_4b_overlap.json > prof\v2_4b_overlap_breakdown.txt 2>&1
echo DONE> ovl_done.txt
