#!/bin/bash
# stage 21, end-to-end test of the v2 commands on two OLD models (swap seed 3, perm seed 0) before the new seeds are touched.
cd "D:/Pycharm Project/fastweight_control" || exit 1
V="--K 1024 --fit-seqs 512 --a-seqs 256 --grid selected --out-tag _v2"
jobs=()
one() { # name task-args seed
  jobs+=("stage21$1_v2_eq_s$3.txt stage19d_groups.py $3 $2 --select greedy --at eq $V")
  jobs+=("stage21$1_v2_cmd_s$3.txt stage19d_groups.py $3 $2 --heads-from stage19d$1_thr0.25_eq_K1024_v2_criteria_s$3.json --at cmd $V")
}
one sw "--name sw --task swap" 3
one ad "--name ad --task perm --long 256" 0
printf '%s\n' "${jobs[@]}" > results/stage21_smoke_jobs.txt
FREE_MB=8000 WAIT_S=20 bash wsl_when_free.sh "${jobs[@]}"
date '+%m-%d %H:%M' > results/stage21_smoke_done
