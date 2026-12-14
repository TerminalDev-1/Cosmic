@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cd /d C:\Users\User\smol_exp\cosmic
nvcc -O3 -arch=sm_89 --shared cuda\cosmic_gpu.cu -lcublas -o cosmic_gpu.dll
if errorlevel 1 exit /b 1
echo === CUDA DLL BUILD OK ===
echo.
echo === PHASE 2.5 TEST 1: 10M Looped Tensor-Core MLA (--opt-gpu, 20s) ===
target\release\cosmic.exe --gpu --preset 10m --accum 8 --secs 20 --opt-gpu --train ..\data\tinyshakespeare.txt
if errorlevel 1 exit /b 1
echo.
echo === PHASE 2.5 TEST 2: 50M-MoE Looped Tensor-Core MLA (8E/Top-2, --opt-ram, 20s) ===
target\release\cosmic.exe --gpu --preset 50m-moe --accum 8 --secs 20 --opt-ram --bpe-file cosmic_bpe_6144.cbpe --train-bin ..\data\cosmic_omni_v4_bpe6144_train.bin --val-bin ..\data\cosmic_omni_v4_bpe6144_val.bin --cpt 2.01
if errorlevel 1 exit /b 1
echo.
echo === PHASE 2.5 TEST 3: 1B-MoE Looped Tensor-Core MLA (16E/Top-2, --opt-ram, 25s) ===
target\release\cosmic.exe --gpu --preset 1b-moe --accum 8 --secs 25 --opt-ram --bpe-file cosmic_bpe_6144.cbpe --train-bin ..\data\cosmic_omni_v4_bpe6144_train.bin --val-bin ..\data\cosmic_omni_v4_bpe6144_val.bin --cpt 2.01
if errorlevel 1 exit /b 1
echo.
echo === PHASE 2.5 TEST 4: 2.5B-MoE Looped Tensor-Core MLA (20E/Top-2, --opt-ram, 25s) ===
target\release\cosmic.exe --gpu --preset 2.5b-moe --accum 8 --secs 25 --opt-ram --bpe-file cosmic_bpe_6144.cbpe --train-bin ..\data\cosmic_omni_v4_bpe6144_train.bin --val-bin ..\data\cosmic_omni_v4_bpe6144_val.bin --cpt 2.01
if errorlevel 1 exit /b 1
