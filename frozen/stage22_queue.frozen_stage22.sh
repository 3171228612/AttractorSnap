#!/bin/bash
# Stage 22: pipeline v3 on one list of models. Usage: bash stage22_queue.sh <queue label> "<name> <seed>" ["<name> <seed>" ...]
# Per model: (1) greedy state heads + snap after '=' with the full table, (2) the same heads after the newline, (3) position by
# criterion A (stage22_choose.py), (4) format check and search for the second group at that position, (5) only if a second
# group was found: both groups snapped, criterion A, format check and the full table again.
# SKIP_V2=1 leaves out (1) and (2) (development on models whose _v2 files exist).
cd "D:/Pycharm Project/fastweight_control" || exit 1
label=$1; shift
q() { FREE_MB=${FREE_MB:-8000} WAIT_S=20 bash wsl_when_free.sh "$1"; }
for m in "$@"; do
  set -- $m; n=$1; s=$2
  t="--name sw --task swap"; [ "$n" = ad ] && t="--name ad --task perm --long 256"
  K="--K 1024 --fit-seqs 512"
  h="--heads-from stage19d${n}_thr0.25_eq_K1024_v2_criteria_s$s.json"
  if [ -z "$SKIP_V2" ]; then
    q "stage22${n}_eq_s$s.txt stage19d_groups.py $s $t --select greedy --at eq $K --a-seqs 256 --grid selected --out-tag _v2"
    q "stage22${n}_cmd_s$s.txt stage19d_groups.py $s $t $h --at cmd $K --a-seqs 256 --grid selected --out-tag _v2"
    at=$(python stage22_choose.py position $n $s | tr -d '\r')
    [ "$at" = cmd ] || [ "$at" = eq ] || { echo "$(date '+%m-%d %H:%M') $n $s: no position, skipped" >> results/stage22_driver.log; continue; }
    q "stage22${n}_fmt_s$s.txt stage19d_groups.py $s $t $h --at $at $K --no-criteria --format --out-tag _v3"
  else
    at=$(python stage22_choose.py position $n $s | tr -d '\r')
  fi
  f=$(python stage22_choose.py heads2file $n $s $at | tr -d '\r')
  echo "$(date '+%m-%d %H:%M') $n $s: position $at, second group file: ${f:-none}" >> results/stage22_driver.log
  [ -n "$f" ] && q "stage22${n}_both_s$s.txt stage19d_groups.py $s $t $h --heads2-from $f --at $at $K --a-seqs 256 --format --grid union --out-tag _v3b"
done
date '+%m-%d %H:%M' > results/stage22_done_$label
