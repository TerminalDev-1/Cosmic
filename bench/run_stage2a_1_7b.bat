@echo off
cd /d C:\Users\User\smol_exp\cosmic
target\release\cosmic.exe --gpu --preset 1.7b-moe --accum 8 --secs 1500 --lr 6.0e-5 --eot-pack --bpe-file cosmic_bpe_6144.cbpe --train-bin ..\data\cosmic_tf_sota_v1_bpe6144_train.bin --val-bin ..\data\cosmic_tf_sota_v1_bpe6144_val.bin --cpt 1.91 --resume cosmic_tf_1_7b_50m.ctrans --save cosmic_tf_1_7b_75m.ctrans > stage2a_1_7b.log 2>&1
