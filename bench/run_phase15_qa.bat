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
echo === PHASE 1.5 TEST A: 10M Looped SRAM-Tiled Flash-MLA (--opt-gpu, 30s + save) ===
target\release\cosmic.exe --gpu --preset 10m --accum 8 --secs 30 --opt-gpu --train ..\data\tinyshakespeare.txt --save phase15_10m_test.ctrans --sample "ROMEO:"
if errorlevel 1 exit /b 1
echo.
echo === PHASE 1.5 TEST B: 10M Resume Parity Check (0s eval-only) ===
target\release\cosmic.exe --gpu --preset 10m --accum 8 --secs 0 --opt-gpu --train ..\data\tinyshakespeare.txt --resume phase15_10m_test.ctrans
if errorlevel 1 exit /b 1
echo.
echo === PHASE 1.5 TEST C: 50M-MoE Looped SRAM-Tiled Flash-MLA (8E/Top-2, --opt-ram, BPE-6144, 30s) ===
target\release\cosmic.exe --gpu --preset 50m-moe --accum 8 --secs 30 --opt-ram --bpe-file cosmic_bpe_6144.cbpe --train ..\data\cosmic_omni_v4_train.txt --val ..\data\cosmic_omni_v4_val.txt --sample "User: Who are you?"
if errorlevel 1 exit /b 1
