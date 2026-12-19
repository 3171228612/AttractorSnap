#!/bin/bash
# Stage 22 development (models already seen, seeds 5-8): the format check and the search for the second group, at the position chosen in stage 21.
cd "D:/Pycharm Project/fastweight_control" || exit 1
jobs=()
one() { # name seed position
  local t="--name sw --task swap"; [ "$1" = ad ] && t="--name ad --task perm --long 256"
  jobs+=("stage22$1_dev_fmt_s$2.txt stage19d_groups.py $2 $t --heads-from stage19d$1_thr0.25_eq_K1024_v2_criteria_s$2.json --at $3 --K 1024 --fit-seqs 512 --no-criteria --format --out-tag _v3")
}
one sw 7 cmd; one sw 6 cmd; one sw 5 cmd; one ad 5 eq; one sw 8 cmd; one ad 6 cmd; one ad 7 eq; one ad 8 eq
FREE_MB=11000 WAIT_S=10 bash wsl_when_free.sh "${jobs[@]}"
date '+%m-%d %H:%M' > results/stage22_dev_done
