@echo off
REM Stage 2 extra QA for checkpoint %1 (tag %2): complete HTML pages, Python and English prompts (csm2a_v2_qa_prompts.txt,
REM none of them in csm2a_v1 / csm2a_v2 train), temp 0.25, --seq 2560 so a whole HTML page fits.
cd /d C:\Users\User\smol_exp\cosmic
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 1.5b --resume %1 --infer --batch 1 --seq 2560 --max-tokens 2200 --temp 0.25 --prompts-file csm2a_v2_qa_prompts.txt ..\data\csm2a_v2_train.txt ..\data\csm2a_v2_val.txt 1 > csm2a_live2_%2.log 2>&1
echo DONE> csm2a_qa2_%2_done.txt
