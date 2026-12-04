@echo off
REM Cosmic v0.7 4.13B - Stages 6-9 on cosmic_omni_v5 (verified synthetic Three.js + v4 replay).
REM Stage 6 switches the 125m checkpoint to the fixed knowledge.rs induction lookup (--kn-upgrade);
REM later stages load the saved CSK7 checkpoints, which already use the fixed lookup.
REM --batch 2 --seq 1024 keeps tokens/step identical to the 4B default (4 x 512) but fits whole
REM Three.js modules in one aligned t=0 window. 25 min per stage, stepped-down LR, atomic saves + 4-bit export.
cd /d C:\Users\User\smol_exp\cosmic
set COMMON=--gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --batch 2 --seq 1024 --cb-bits 4
set DATA=..\data\cosmic_omni_v5_train.txt ..\data\cosmic_omni_v5_val.txt 1500

.\target\release\cosmic.exe %COMMON% --kn-upgrade --lr 3.5e-5 --resume cosmic_v07_4b_omni_125m.ccosmic --save cosmic_v07_4b_omni_150m.ccosmic --export-cb cosmic_v07_4b_omni_150m_cb4.ccosmic-cb %DATA% > train_v07_4b_stage6.log 2>&1
if errorlevel 1 exit /b 1
.\target\release\cosmic.exe %COMMON% --lr 2.0e-5 --resume cosmic_v07_4b_omni_150m.ccosmic --save cosmic_v07_4b_omni_175m.ccosmic --export-cb cosmic_v07_4b_omni_175m_cb4.ccosmic-cb %DATA% > train_v07_4b_stage7.log 2>&1
if errorlevel 1 exit /b 1
.\target\release\cosmic.exe %COMMON% --lr 1.0e-5 --resume cosmic_v07_4b_omni_175m.ccosmic --save cosmic_v07_4b_omni_200m.ccosmic --export-cb cosmic_v07_4b_omni_200m_cb4.ccosmic-cb %DATA% > train_v07_4b_stage8.log 2>&1
if errorlevel 1 exit /b 1
.\target\release\cosmic.exe %COMMON% --lr 5.0e-6 --resume cosmic_v07_4b_omni_200m.ccosmic --save cosmic_v07_4b_omni_225m.ccosmic --export-cb cosmic_v07_4b_omni_225m_cb4.ccosmic-cb %DATA% > train_v07_4b_stage9.log 2>&1
if errorlevel 1 exit /b 1
echo ALL_STAGES_DONE > stages_6_9_done.txt
