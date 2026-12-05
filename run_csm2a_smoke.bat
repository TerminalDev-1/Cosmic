@echo off
REM CSM2A-1.5B batch-size smoke test on csm2a_v1 (from scratch, 120 s each, no checkpoint): pick the micro-batch.
cd /d C:\Users\User\smol_exp\cosmic
set D=..\data\csm2a_v1_train.txt ..\data\csm2a_v1_val.txt
set A=--gpu --bpe --vocab 6144 --preset 1.5b --accum 4 --aligned --pack --seq 1024 --eval-examples 64
.\target\release\cosmic.exe %A% --batch 4 %D% 120 > csm2a_smoke_b4.log 2>&1
.\target\release\cosmic.exe %A% --batch 8 %D% 120 > csm2a_smoke_b8.log 2>&1
echo DONE> csm2a_smoke_done.txt
