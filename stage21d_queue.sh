#!/bin/bash
# Stage 21 step 3 (diagnostic after the results): which heads outside the state heads make the model print a variable name
# in place of the answer. Argument: smoke, 6 or 7 (swap seed).
cd "D:/Pycharm Project/fastweight_control" || exit 1
D="--name sw --task swap --at cmd --K 1024 --fit-seqs 512 --no-criteria"
case "$1" in
  smoke) s=7; x="--fscan 256:1:128:64 --fscan-seqs 16 --out-tag _v2fsmoke"; log=stage21sw_fscan_smoke.txt ;;
  6) s=6; x="--fscan 1024:64:512:64 --fscan-seqs 128 --out-tag _v2f"; log=stage21sw_fscan_s6.txt ;;
  7) s=7; x="--fscan 1024:1:512:64 --fscan-seqs 64 --out-tag _v2f"; log=stage21sw_fscan_s7.txt ;;
  *) exit 1 ;;
esac
FREE_MB=8000 WAIT_S=10 bash wsl_when_free.sh "$log stage19d_groups.py $s $D --heads-from stage19dsw_thr0.25_eq_K1024_v2_criteria_s$s.json $x"
date '+%m-%d %H:%M' > results/stage21d_done_$1
