@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cd /d C:\Users\User\smol_exp\cosmic
nvcc -O3 -arch=sm_89 phase0_pcie_bench.cu -lcublas -o phase0_pcie_bench.exe
if errorlevel 1 exit /b 1
phase0_pcie_bench.exe
