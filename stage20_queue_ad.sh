#!/bin/bash
# Stage 20, permutation model: seeds 1-4, training then the frozen pipeline of stage 19 (seed 1 was trained before
# the first queue was interrupted on 12-13 at about 21:57; its pipeline run is repeated in full).
cd "D:/Pycharm Project/fastweight_control" || exit 1
P="--name ad --task perm --at eq --long 256 --lengths 64 128 256 512 1024 --grid selected"
T="--name ad --max-mult 8 --mem 0.3"
FREE_MB=9000 WAIT_S=10 bash wsl_when_free.sh \
 "stage19ad_groups_eq_s1.txt stage19d_groups.py 1 $P" \
 "stage18ad_train_s2.txt stage18_official.py --train 2 $T" "stage19ad_groups_eq_s2.txt stage19d_groups.py 2 $P" \
 "stage18ad_train_s3.txt stage18_official.py --train 3 $T" "stage19ad_groups_eq_s3.txt stage19d_groups.py 3 $P" \
 "stage18ad_train_s4.txt stage18_official.py --train 4 $T" "stage19ad_groups_eq_s4.txt stage19d_groups.py 4 $P"
date '+%m-%d %H:%M' > results/stage20_ad_done
