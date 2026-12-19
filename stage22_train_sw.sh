#!/bin/bash
# Stage 22 preparation: train seeds 9-12 (sw) with the same command as seeds 0-8; training and the no-snap table only.
cd "D:/Pycharm Project/fastweight_control" || exit 1
T="--name sw --task swap --max-mult 8 --mem 0.3"
FREE_MB=9000 WAIT_S=10 bash wsl_when_free.sh \
 "stage18sw_train_s9.txt stage18_official.py --train 9 $T" "stage18sw_train_s10.txt stage18_official.py --train 10 $T" \
 "stage18sw_train_s11.txt stage18_official.py --train 11 $T" "stage18sw_train_s12.txt stage18_official.py --train 12 $T"
date '+%m-%d %H:%M' > results/stage22_train_sw_done
