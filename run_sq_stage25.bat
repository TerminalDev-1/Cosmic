@echo off
REM Space Quantization 25-minute validation stage (--sq): 4B resumed from cosmic_v07_4b_omni_200m.ccosmic,
REM --aligned --pack --opt4 --batch 2 --seq 1024 --accum 4, WSD peak LR 2e-5, cosmic_omni_v6 (20% replay), 1500 s.
REM Test checkpoint (v0.7 stays paused); renamed with its finish date/time afterwards.
cd /d C:\Users\User\smol_exp\cosmic
set V6=..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --accum 4 --opt4 --sq --aligned --pack --batch 2 --seq 1024 --eval-examples 256 --lr 2e-5 --resume cosmic_v07_4b_omni_200m.ccosmic --save cosmic_v07_4b_sq_stage25.ccosmic %V6% 1500 > sq_stage25.log 2>&1
echo DONE> sq_stage25_done.txt
