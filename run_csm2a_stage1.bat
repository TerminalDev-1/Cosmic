@echo off
REM CSM2A-1.5B Stage 1 (0 -> 60 min, from scratch) on csm2a_v1: English + identity + Three.js + basic coding.
REM 1.5b preset (12 layers x 14 experts, Top-2, ~1.50B total / ~0.31B active), Cosmic Quantization + 4-bit momentum
REM (preset defaults), --aligned --pack --batch 8 --seq 1024 (smoke: 7,584 real tok/s, 3.83 GB vs batch 4: 6,101), WSD schedule over the 60 min (5%% warmup, flat to 70%%, cosine), auto LR.
REM Milestone checkpoints (+ 4-bit Cosmic Compression export) at 25 and 50 min; final at 60 min.
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --accum 4 --aligned --pack --batch 8 --seq 1024 --eval-examples 256 --save-prefix csm2a_1p5b_s1 --save-at 25,50 --save csm2a_1p5b_s1_60m.ccosmic --export-cb csm2a_1p5b_s1_60m_cb4.ccosmic-cb --cb-bits 4 ..\data\csm2a_v1_train.txt ..\data\csm2a_v1_val.txt 3600 > train_csm2a_1p5b_stage1.log 2>&1
echo DONE> csm2a_stage1_done.txt
