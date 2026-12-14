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
echo === PURE-VRAM TEST 1: 50M-MoE Parity Gate (20s, 0 MB Pinned RAM!) ===
target\release\cosmic.exe --gpu --preset 50m-moe --accum 8 --secs 20 --bpe-file cosmic_bpe_6144.cbpe --train-bin ..\data\cosmic_omni_v4_bpe6144_train.bin --val-bin ..\data\cosmic_omni_v4_bpe6144_val.bin --cpt 2.01
if errorlevel 1 exit /b 1
echo.
echo === PURE-VRAM TEST 2: 1B-MoE (1.11B / 3.30B eff, 25s, 0 MB Pinned RAM!) ===
target\release\cosmic.exe --gpu --preset 1b-moe --accum 8 --secs 25 --bpe-file cosmic_bpe_6144.cbpe --train-bin ..\data\cosmic_omni_v4_bpe6144_train.bin --val-bin ..\data\cosmic_omni_v4_bpe6144_val.bin --cpt 2.01
if errorlevel 1 exit /b 1
echo.
echo === PURE-VRAM TEST 3: 2.5B-MoE (2.30B / 6.86B eff, 25s, 0 MB Pinned RAM!) ===
target\release\cosmic.exe --gpu --preset 2.5b-moe --accum 8 --secs 25 --bpe-file cosmic_bpe_6144.cbpe --train-bin ..\data\cosmic_omni_v4_bpe6144_train.bin --val-bin ..\data\cosmic_omni_v4_bpe6144_val.bin --cpt 2.01
if errorlevel 1 exit /b 1
echo.
echo === PURE-VRAM TEST 4: 4B-MoE UNLOCKED! (4.0B / 12.0B eff, 25s, 0 MB Pinned RAM!) ===
target\release\cosmic.exe --gpu --preset 4b-moe --accum 8 --secs 25 --bpe-file cosmic_bpe_6144.cbpe --train-bin ..\data\cosmic_omni_v4_bpe6144_train.bin --val-bin ..\data\cosmic_omni_v4_bpe6144_val.bin --cpt 2.01
if errorlevel 1 exit /b 1
