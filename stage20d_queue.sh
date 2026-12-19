#!/bin/bash
# stage 20 step 4 (development on the 10 old models): greedy transplant selection, snap after '=', criteria only.
cd "D:/Pycharm Project/fastweight_control" || exit 1
jobs=()
for s in 4 1 0 2 3; do
  jobs+=("stage20sw_greedy_s$s.txt stage19d_groups.py $s --name sw --task swap --select greedy --at eq")
  jobs+=("stage20ad_greedy_s$s.txt stage19d_groups.py $s --name ad --task perm --select greedy --at eq --long 256")
done
FREE_MB=11000 WAIT_S=5 bash wsl_when_free.sh "${jobs[@]}"
date '+%m-%d %H:%M' > results/stage20d_done
