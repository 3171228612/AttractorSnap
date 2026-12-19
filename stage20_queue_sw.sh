#!/bin/bash
# Stage 20, swap model: seeds 1-4, training then the frozen pipeline of stage 19 (seed 1 was trained before the
# first queue was interrupted on 12-13 at about 21:57; its pipeline run is repeated in full).
cd "D:/Pycharm Project/fastweight_control" || exit 1
P="--name sw --task swap --grid selected"
T="--name sw --task swap --max-mult 8 --mem 0.3"
FREE_MB=9000 WAIT_S=10 bash wsl_when_free.sh \
 "stage19sw_groups_s1.txt stage19d_groups.py 1 $P" \
 "stage18sw_train_s2.txt stage18_official.py --train 2 $T" "stage19sw_groups_s2.txt stage19d_groups.py 2 $P" \
 "stage18sw_train_s3.txt stage18_official.py --train 3 $T" "stage19sw_groups_s3.txt stage19d_groups.py 3 $P" \
 "stage18sw_train_s4.txt stage18_official.py --train 4 $T" "stage19sw_groups_s4.txt stage19d_groups.py 4 $P"
date '+%m-%d %H:%M' > results/stage20_sw_done
