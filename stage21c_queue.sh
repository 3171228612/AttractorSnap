#!/bin/bash
# Stage 21 step 2, supplement: which tokens are printed in place of the answer. Argument: 6 or 7 (swap seed).
cd "D:/Pycharm Project/fastweight_control" || exit 1
D="--name sw --task swap --at cmd --K 1024 --fit-seqs 512 --no-criteria --out-tag _v2diag2"
case "$1" in 6) cells="512:64 1024:64" ;; 7) cells="256:1 1024:1" ;; *) exit 1 ;; esac
FREE_MB=8000 WAIT_S=10 bash wsl_when_free.sh "stage21sw_diag2_s$1.txt stage19d_groups.py $1 $D --heads-from stage19dsw_thr0.25_eq_K1024_v2_criteria_s$1.json --diag $cells"
date '+%m-%d %H:%M' > results/stage21c_done_$1
