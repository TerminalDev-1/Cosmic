@echo off
REM Cosmic v0.7 4.13B - two 25-minute training runs from the 200m checkpoint on cosmic_omni_v6 (phase A data:
REM prompt-to-checklist drills + minimal pairs + short v5 Three.js + 20%% replay, 768-token windows x 3).
REM Run A: WSD peak LR 2.0e-5. Run B: resumes run A, WSD peak LR 1.0e-5, plus the 4-bit export.
REM Each checkpoint is renamed to the UK time (Europe/London) its run finished: cosmic_v07_4b_YYYY-MM-DD-HHMM.ccosmic.
REM Afterwards: prompt-shuffle diagnostic on both checkpoints, then the fast held-out Three.js benchmark on run B.
cd /d C:\Users\User\smol_exp\cosmic
set DATA=..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt
set ARGS=--gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --batch 3 --seq 768

.\target\release\cosmic.exe %ARGS% --lr 2.0e-5 --resume cosmic_v07_4b_omni_200m.ccosmic --save run_a.ccosmic %DATA% 1500 > train_v07_4b_run_a.log 2>&1
if not exist run_a.ccosmic exit /b 1
call :stamp
set CK_A=cosmic_v07_4b_%TS%.ccosmic
ren run_a.ccosmic %CK_A%
ren train_v07_4b_run_a.log train_v07_4b_%TS%.log
echo %CK_A%> run_a_name.txt

.\target\release\cosmic.exe %ARGS% --lr 1.0e-5 --resume %CK_A% --save run_b.ccosmic --export-cb run_b_cb4.ccosmic-cb --cb-bits 4 %DATA% 1500 > train_v07_4b_run_b.log 2>&1
if not exist run_b.ccosmic exit /b 1
call :stamp
set CK_B=cosmic_v07_4b_%TS%.ccosmic
ren run_b.ccosmic %CK_B%
ren run_b_cb4.ccosmic-cb cosmic_v07_4b_%TS%_cb4.ccosmic-cb
ren train_v07_4b_run_b.log train_v07_4b_%TS%.log
echo %CK_B%> run_b_name.txt

for %%K in (%CK_A% %CK_B%) do (
  for %%V in (correct shuffled) do (
    .\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --aligned --batch 3 --seq 768 --resume %%K ..\data\diag_drill_%%V.txt ..\data\diag_drill_%%V.txt 0 > diag_%%~nK_drill_%%V.log 2>&1
  )
)
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --infer --batch 1 --seq 1024 --max-tokens 700 --resume %CK_B% --prompts-file bench_threejs_v1_fast_prompts.txt ..\data\cosmic_omni_v5_train.txt ..\data\cosmic_omni_v5_val.txt 1 > bench_fast_%TS%.log 2>&1
echo DONE> run_2x25_done.txt
exit /b 0

:stamp
for /f %%T in ('powershell -NoProfile -Command "[TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTime]::UtcNow, 'GMT Standard Time').ToString('yyyy-MM-dd-HHmm')"') do set TS=%%T
exit /b 0
