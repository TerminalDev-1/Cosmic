@echo off
REM 2026-12-05 batch: 6b ladder smoke (pageable-master fallback) then the CQ-by-default A/B.
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 6b --accum 4 --aligned --pack --batch 2 --seq 1024 --eval-examples 64 ..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt 90 > ladder_6b.log 2>&1
call run_cq_default_ab.bat
