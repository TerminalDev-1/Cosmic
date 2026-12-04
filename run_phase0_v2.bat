@echo off
REM Cosmic V2 Phase 0 A/B (cosmic-v2 branch): 50M dense, same data / seed / batch / wall time, from scratch.
REM   Arm A: --slots 0  (exact v0.7 block)
REM   Arm B: --slots 64 (Cosmic Attention: 64 memory slots x 64 per layer)
REM Data: cosmic_omni_v6 phase A (prompt-to-checklist drills + minimal pairs + short v5 Three.js + 20%% replay).
REM Then for both arms: prompt-shuffle diagnostic (drills + Three.js, correct vs deranged prompts), drill
REM attribute accuracy (generated checklists vs reference), and the 4,096-token needle recall probe.
REM Checkpoints are renamed to the UK time (Europe/London) their run finished.
cd /d C:\Users\User\smol_exp\cosmic
set DATA=..\data\cosmic_omni_v6_train.txt ..\data\cosmic_omni_v6_val.txt
set ARGS=--gpu --bpe --vocab 6144 --preset 50m --aligned --batch 16 --seq 512
set BUDGET=720

.\target\release\cosmic.exe %ARGS% --slots 0 --save p0_a.ccosmic %DATA% %BUDGET% > phase0_train_a.log 2>&1
if not exist p0_a.ccosmic exit /b 1
call :stamp
set CK_A=cosmic_v2_phase0_v07block_50m_%TS%.ccosmic
ren p0_a.ccosmic %CK_A%

.\target\release\cosmic.exe %ARGS% --slots 64 --save p0_b.ccosmic %DATA% %BUDGET% > phase0_train_b.log 2>&1
if not exist p0_b.ccosmic exit /b 1
call :stamp
set CK_B=cosmic_v2_phase0_slots64_50m_%TS%.ccosmic
ren p0_b.ccosmic %CK_B%
echo %CK_A% %CK_B%> phase0_names.txt

call :evalarm a 0 %CK_A%
call :evalarm b 64 %CK_B%
.\target\release\cosmic.exe --gpu --needle 90 --slots 0 > phase0_needle_a.log 2>&1
.\target\release\cosmic.exe --gpu --needle 90 --slots 64 > phase0_needle_b.log 2>&1
echo DONE> phase0_done.txt
exit /b 0

:evalarm
for %%D in (diag_drill diag_tjs) do (
  for %%V in (correct shuffled) do (
    .\target\release\cosmic.exe %ARGS% --slots %2 --eval-examples 256 --resume %3 ..\data\%%D_%%V.txt ..\data\%%D_%%V.txt 0 > phase0_diag_%1_%%D_%%V.log 2>&1
  )
)
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 50m --infer --batch 1 --seq 512 --max-tokens 160 --temp 0.1 --slots %2 --resume %3 --prompts-file phase0_drill_prompts.txt %DATA% 1 > phase0_drill_%1.log 2>&1
exit /b 0

:stamp
for /f %%T in ('powershell -NoProfile -Command "[TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTime]::UtcNow, 'GMT Standard Time').ToString('yyyy-MM-dd-HHmm')"') do set TS=%%T
exit /b 0
