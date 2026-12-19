#!/bin/bash
# Stage 21 step 4 (after the results, on models already seen): the heads found in step 3 get their own codewords and are snapped too.
# Argument: 6 or 7 (swap seed).
cd "D:/Pycharm Project/fastweight_control" || exit 1
D="--name sw --task swap --at cmd --K 1024 --fit-seqs 512 --no-criteria --grid union --heads-from stage19dsw_thr0.25_eq_K1024_v2_criteria_s$1.json"
case "$1" in
  6) one="L16H6"; many="L16H3 L16H6 L17H7" ;;
  7) one="L14H0"; many="L13H7 L14H0 L16H2 L17H7" ;;
  *) exit 1 ;;
esac
FREE_MB=8000 WAIT_S=10 bash wsl_when_free.sh \
  "stage21sw_fix_one_s$1.txt stage19d_groups.py $1 $D --heads2 $one --out-tag _v2fix_one" \
  "stage21sw_fix_many_s$1.txt stage19d_groups.py $1 $D --heads2 $many --out-tag _v2fix_many"
date '+%m-%d %H:%M' > results/stage21e_done_$1
