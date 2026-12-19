#!/bin/bash
# Stage 23, added afterwards: the evaluation table for control models whose added training did NOT reach the target
# (stage23_longer.py skips the table in the run that failed; started again it loads the saved model and makes it).
# Waits for the rerun to end, then one model at a time. Usage: bash stage23_failed_eval.sh
cd "D:/Pycharm Project/fastweight_control" || exit 1
Q=results/stage18_queue.log
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r'; }
until [ -f results/stage23_rerun_done ]; do sleep 30; done
for nm in sw ad; do
  task=swap; [ $nm = ad ] && task=perm
  for seed in 9 10 11 12; do
    t="results/stage18${nm}L_train_s$seed.json"; e="results/stage18${nm}L_eval_s$seed.json"; log="stage23${nm}_failedeval_s$seed.txt"
    [ -f "$t" ] && grep -q '"failed": true' "$t" || continue
    try=0
    while [ ! -f "$e" ] && [ $try -lt 3 ]; do
      try=$((try + 1)); n=0
      while [ $n -lt 5 ]; do v=$(vram); if [ -n "$v" ] && [ "$v" -lt 4000 ]; then n=$((n + 1)); else n=0; fi; sleep 10; done
      echo "$(date '+%m-%d %H:%M') start (table for a failed control): $log" >> $Q
      bash guard_wsl.sh $log stage23_longer.py $seed --name $nm --task $task > /dev/null
      [ -f "$e" ] && echo "$(date '+%m-%d %H:%M') finished (table exists): $log" >> $Q
    done
  done
done
date '+%m-%d %H:%M' > results/stage23_failed_eval_done
