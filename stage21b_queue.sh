#!/bin/bash
# Stage 21 step 2 (diagnostic with labels, after the results): is the state in the snapped heads right when the answer is wrong?
# Argument: smoke (old model, swap seed 3), 5, 6 or 7 (swap seed).
cd "D:/Pycharm Project/fastweight_control" || exit 1
D="--name sw --task swap --at cmd --K 1024 --fit-seqs 512 --no-criteria --out-tag _v2diag"
case "$1" in
  smoke) s=3; cells="64:8 256:1" ;;
  5) s=5; cells="1024:1 512:64 1024:8" ;;
  6) s=6; cells="256:64 512:64 1024:64 1024:8" ;;
  7) s=7; cells="64:1 256:1 1024:1 1024:8" ;;
  *) exit 1 ;;
esac
FREE_MB=8000 WAIT_S=10 bash wsl_when_free.sh "stage21sw_diag_s$s.txt stage19d_groups.py $s $D --heads-from stage19dsw_thr0.25_eq_K1024_v2_criteria_s$s.json --diag $cells"
date '+%m-%d %H:%M' > results/stage21b_done_$1
