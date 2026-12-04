@echo off
REM Sequence packing A/B (--pack), equal wall time, same seed and data, from scratch:
REM   50M dense, --aligned --batch 16 --seq 512, cosmic_omni_v6, 150 s: unpacked vs packed
REM   4B MoE,   --aligned --batch 2 --seq 1024 --accum 4, cosmic_omni_v5, 150 s: unpacked vs packed
REM Evals are one example per row in both arms (256 fixed val examples), so val BPC is comparable.
cd /d C:\Users\User\smol_exp\cosmic
set V6=..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt
set V5=..\data\cosmic_omni_v5_train.txt ..\data\cosmic_omni_v5_val.txt
set A50=--gpu --bpe --vocab 6144 --preset 50m --aligned --batch 16 --seq 512 --eval-examples 256
set A4B=--gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --batch 2 --seq 1024 --eval-examples 64

.\target\release\cosmic.exe %A50% %V6% 150 > pack_50m_unpacked.log 2>&1
.\target\release\cosmic.exe %A50% --pack %V6% 150 > pack_50m_packed.log 2>&1
.\target\release\cosmic.exe %A4B% %V5% 150 > pack_4b_unpacked.log 2>&1
.\target\release\cosmic.exe %A4B% --pack %V5% 150 > pack_4b_packed.log 2>&1
echo DONE> pack_done.txt
