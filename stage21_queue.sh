#!/bin/bash
# Stage 21: pipeline v2 (frozen in README on 12-14) on the new models, seeds 5-8. Argument: 1, 2 or 3 (three queues side by side).
# Per model: greedy head selection + snap after '=' with the full table, then the same heads with the snap after the newline.
cd "D:/Pycharm Project/fastweight_control" || exit 1
V="--K 1024 --fit-seqs 512 --a-seqs 256 --grid selected --out-tag _v2"
jobs=()
one() { # name seed
  local t="--name sw --task swap"; [ "$1" = ad ] && t="--name ad --task perm --long 256"
  jobs+=("stage21$1_v2_eq_s$2.txt stage19d_groups.py $2 $t --select greedy --at eq $V")
  jobs+=("stage21$1_v2_cmd_s$2.txt stage19d_groups.py $2 $t --heads-from stage19d$1_thr0.25_eq_K1024_v2_criteria_s$2.json --at cmd $V")
}
case "$1" in
  1) one sw 5; one ad 5; one sw 8 ;;
  2) one sw 6; one ad 6; one ad 8 ;;
  3) one sw 7; one ad 7 ;;
  *) exit 1 ;;
esac
printf '%s\n' "${jobs[@]}" > results/stage21_jobs_$1.txt
FREE_MB=8000 WAIT_S=20 bash wsl_when_free.sh "${jobs[@]}"
date '+%m-%d %H:%M' > results/stage21_done_$1
