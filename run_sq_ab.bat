@echo off
REM Space Quantization A/B (--sq, throughput step 4), equal wall time, same seed and data, all with --pack, --opt4
REM and the overlapped optimizer. Baseline = Block-64 INT8 experts on the GPU; SQ = 4-bit palette codes on the GPU
REM + INT8 masters in pinned RAM.
REM   50M MoE 8E/Top-2 from scratch, --int8-weights --pinned-opt, cosmic_omni_v6, 300 s
REM   4B MoE resumed from cosmic_v07_4b_omni_200m.ccosmic, --lr 2e-5, cosmic_omni_v6, 600 s
REM     (test runs only, no checkpoint saved; v0.7 stays paused)
cd /d C:\Users\User\smol_exp\cosmic
set V6=..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt
set A50=--gpu --bpe --vocab 6144 --preset 50m --experts 8 --top-k 2 --int8-weights --pinned-opt --opt4 --aligned --pack --batch 16 --seq 512 --eval-examples 256
set A4B=--gpu --bpe --vocab 6144 --preset 4b --accum 4 --opt4 --aligned --pack --batch 2 --seq 1024 --eval-examples 256 --lr 2e-5 --resume cosmic_v07_4b_omni_200m.ccosmic

.\target\release\cosmic.exe %A50% %V6% 300 > sq_50m_int8.log 2>&1
.\target\release\cosmic.exe %A50% --sq %V6% 300 > sq_50m_sq.log 2>&1
.\target\release\cosmic.exe %A4B% --no-sq %V6% 600 > sq_4b_int8.log 2>&1
.\target\release\cosmic.exe %A4B% --sq %V6% 600 > sq_4b_sq.log 2>&1
echo DONE> sq_done.txt
