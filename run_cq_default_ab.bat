@echo off
REM Cosmic Quantization (CQ) as the default on every model (2026-12-05): old default (--no-cq = BF16 weights,
REM optimizer state in VRAM) vs new default (CQ: 4-bit palette FFN/expert codes on the GPU + INT8 masters and
REM optimizer state in pinned RAM). Equal wall time (300 s), same seed and data, cosmic_omni_v6, --pack.
REM   50M Dense and 50M MoE 8E/Top-2, from scratch, test runs only (no checkpoints saved).
cd /d C:\Users\User\smol_exp\cosmic
set V6=..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt
set A=--gpu --bpe --vocab 6144 --preset 50m --aligned --pack --batch 16 --seq 512 --eval-examples 256

.\target\release\cosmic.exe %A% --no-cq %V6% 300 > cq_50m_dense_off.log 2>&1
.\target\release\cosmic.exe %A% %V6% 300 > cq_50m_dense_on.log 2>&1
.\target\release\cosmic.exe %A% --experts 8 --top-k 2 --no-cq %V6% 300 > cq_50m_moe_off.log 2>&1
.\target\release\cosmic.exe %A% --experts 8 --top-k 2 %V6% 300 > cq_50m_moe_on.log 2>&1
echo DONE> cq_ab_done.txt
