#!/bin/bash
# Stage 24: the final snap configuration of stage 22 (pipeline v3, nothing chosen again) on longer inputs: 2048 and
# 4096 commands, a print after every 1, 8, 32, 64. Same commands as stage22_queue.sh steps (2)/(5) with other lengths.
# A model is done when its table file exists (wsl_when_free.sh is not used: it can take a killed job for a finished one).
# Usage: bash stage24_queue.sh all      (one lane: bash stage24_queue.sh lane "<name> <seed>" ...)
cd "D:/Pycharm Project/fastweight_control" || exit 1
Q=results/stage18_queue.log
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r'; }
lane() {
  for m in "$@"; do
    set -- $m; local n=$1 s=$2 try=0
    local t="--name sw --task swap"; [ "$n" = ad ] && t="--name ad --task perm --long 256"
    local at=$(python stage22_choose.py position $n $s | tr -d '\r')
    [ "$at" = cmd ] || [ "$at" = eq ] || { echo "$(date '+%m-%d %H:%M') stage 24 $n $s: no position, skipped" >> $Q; continue; }
    local part=""; [ "$at" = eq ] && part="_eq"
    local f=$(python stage22_choose.py heads2file $n $s $at | tr -d '\r')
    local more="--grid selected --out-tag _v3long" res="results/stage19d${n}_thr0.25${part}_K1024_v3long_selected_K1024_s$s.json"
    if [ -n "$f" ]; then more="--heads2-from $f --grid union --out-tag _v3blong"; res="results/stage19d${n}_thr0.25${part}_K1024_v3blong_union_K1024_s$s.json"; fi
    local log="stage24${n}_long_s$s.txt"
    while [ ! -f "$res" ]; do
      try=$((try + 1))
      if [ $try -gt 6 ]; then echo "$(date '+%m-%d %H:%M') GAVE UP after 6 starts: $log" >> $Q; break; fi
      k=0
      while [ $k -lt 5 ]; do v=$(vram); if [ -n "$v" ] && [ "$v" -lt "${FREE_MB:-9500}" ]; then k=$((k + 1)); else k=0; fi; sleep "${WAIT_S:-10}"; done
      echo "$(date '+%m-%d %H:%M') start (stage 24, position $at${f:+, two groups}): $log" >> $Q
      [ -f "results/$log" ] && cat "results/$log" >> "results/$log.earlier"
      bash guard_wsl.sh $log stage19d_groups.py $s $t --heads-from stage19d${n}_thr0.25_eq_K1024_v2_criteria_s$s.json --at $at --K 1024 --fit-seqs 512 --a-seqs 256 $more --lengths 2048 4096 --spacings 1 8 32 64 > /dev/null
      echo "$(date '+%m-%d %H:%M') ended: $log (table file: $([ -f "$res" ] && echo yes || echo NO))" >> $Q
    done
  done
}
case $1 in
  lane) shift; lane "$@" ;;
  all)
    WAIT_S=10 bash stage24_queue.sh lane "sw 9" "ad 9" "sw 12" &
    sleep 120
    WAIT_S=13 bash stage24_queue.sh lane "sw 10" "ad 10" "ad 12" &
    sleep 120
    WAIT_S=17 bash stage24_queue.sh lane "sw 11" "ad 11" &
    wait
    date '+%m-%d %H:%M' > results/stage24_done ;;
esac
