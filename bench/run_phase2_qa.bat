@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cd /d C:\Users\User\smol_exp\cosmic
nvcc -O3 -arch=sm_89 --shared cuda\cosmic_gpu.cu -lcublas -o cosmic_gpu.dll
if errorlevel 1 exit /b 1
echo === CUDA DLL BUILD OK ===
cargo build --release --features gpu
if errorlevel 1 exit /b 1
echo === RUST GPU BUILD OK ===
echo.
echo === STEP 1: Build Pre-Tokenized Binary Shards + 1B-MoE Live Verification (30s) ===
target\release\cosmic.exe --gpu --preset 1b-moe --accum 8 --secs 30 --opt-ram --bpe-file cosmic_bpe_6144.cbpe --train ..\data\cosmic_omni_v4_train.txt --val ..\data\cosmic_omni_v4_val.txt --save-bin ..\data\cosmic_omni_v4_bpe6144
if errorlevel 1 exit /b 1
echo.
echo === STEP 2: 2.5B-MoE Live Verification from Binary Shard (30s, instant load!) ===
target\release\cosmic.exe --gpu --preset 2.5b-moe --accum 8 --secs 30 --opt-ram --bpe-file cosmic_bpe_6144.cbpe --train-bin ..\data\cosmic_omni_v4_bpe6144_train.bin --val-bin ..\data\cosmic_omni_v4_bpe6144_val.bin --cpt 2.01
if errorlevel 1 exit /b 1
