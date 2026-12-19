#!/bin/bash
# Stage 23b (added after seeing stage 23): the same control for the four perm models of seeds 9-12, with the peak
# learning rate of the added stages lowered from 5e-4 to 1e-4 (--lr 1e-4, result files tagged L2). One model at a
# time. A model counts as done when both result files exist; a run that did not reach the target is started once
# more, which only makes its table. Waits for the stage-23 jobs to end. Usage: bash stage23b_queue.sh
cd "D:/Pycharm Project/fastweight_control" || exit 1
Q=results/stage18_queue.log
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r'; }
until [ -f results/stage23_failed_eval_done ]; do sleep 30; done
for seed in 9 10 11 12; do
  log="stage23bad_long_s$seed.txt"; try=0
  while [ ! -f "results/stage18adL2_train_s$seed.json" ] || [ ! -f "results/stage18adL2_eval_s$seed.json" ]; do
    try=$((try + 1))
    if [ $try -gt 8 ]; then echo "$(date '+%m-%d %H:%M') GAVE UP after 8 starts: $log" >> $Q; break; fi
    n=0
    while [ $n -lt 5 ]; do v=$(vram); if [ -n "$v" ] && [ "$v" -lt 4000 ]; then n=$((n + 1)); else n=0; fi; sleep 10; done
    echo "$(date '+%m-%d %H:%M') start (stage 23b, lr 1e-4): $log" >> $Q
    [ -f "results/$log" ] && cat "results/$log" >> "results/$log.earlier"
    bash guard_wsl.sh $log stage23_longer.py $seed --name ad --task perm --tag L2 --lr 1e-4 > /dev/null
    echo "$(date '+%m-%d %H:%M') ended: $log ($(ls results/stage18adL2_*_s$seed.json 2>/dev/null | wc -l) result files)" >> $Q
  done
done
date '+%m-%d %H:%M' > results/stage23b_done
