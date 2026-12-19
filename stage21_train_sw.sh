#!/bin/bash
# Stage 21 preparation: train seeds 5-8 (sw) with the same command as seeds 0-4; training and the no-snap table only.
cd "D:/Pycharm Project/fastweight_control" || exit 1
T="--name sw --task swap --max-mult 8 --mem 0.3"
FREE_MB=9000 WAIT_S=10 bash wsl_when_free.sh \
 "stage18sw_train_s5.txt stage18_official.py --train 5 $T" "stage18sw_train_s6.txt stage18_official.py --train 6 $T" \
 "stage18sw_train_s7.txt stage18_official.py --train 7 $T" "stage18sw_train_s8.txt stage18_official.py --train 8 $T"
date '+%m-%d %H:%M' > results/stage21_train_sw_done
