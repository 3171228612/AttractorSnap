#!/bin/bash
# Stage 23, second start: finishes the control runs that the first queues left unfinished. wsl_when_free.sh wrote
# "finished" for a job that the OTHER job's memory guard had killed, so here a job counts as done only when its
# result files exist: stage18<name>L_train_s<seed>.json, and stage18<name>L_eval_s<seed>.json unless training failed.
# Two lanes side by side with a smaller memory cap (--mem 0.32, so two jobs stay under the 13.5 GB guard); a job that
# runs out of memory under that cap goes to results/stage23_solo.txt and is run alone with the usual cap at the end.
# Training resumes from its checkpoint. Usage: bash stage23_rerun.sh all      (lanes: bash stage23_rerun.sh lane <mem> "<name> <seed>" ...)
cd "D:/Pycharm Project/fastweight_control" || exit 1
Q=results/stage18_queue.log
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r'; }
complete() {  # <name> <seed>
  local t="results/stage18$1L_train_s$2.json"
  [ -f "$t" ] || return 1
  grep -q '"failed": true' "$t" && return 0
  [ -f "results/stage18$1L_eval_s$2.json" ]
}
lane() {  # <mem> "<name> <seed>" ...
  local mem=$1; shift
  for job in "$@"; do
    set -- $job
    local nm=$1 seed=$2 task=swap log="stage23$1_long_s$2.txt" try=0
    [ "$nm" = ad ] && task=perm
    while ! complete $nm $seed; do
      try=$((try + 1))
      if [ $try -gt 8 ]; then echo "$(date '+%m-%d %H:%M') GAVE UP after 8 starts: $log" >> $Q; break; fi
      n=0
      while [ $n -lt 5 ]; do
        v=$(vram)
        if [ -n "$v" ] && [ "$v" -lt "${FREE_MB:-8000}" ]; then n=$((n + 1)); else n=0; fi
        sleep "${WAIT_S:-10}"
      done
      echo "$(date '+%m-%d %H:%M') start (rerun, mem $mem): $log" >> $Q
      [ -f "results/$log" ] && cat "results/$log" >> "results/$log.earlier"
      bash guard_wsl.sh $log stage23_longer.py $seed --name $nm --task $task --mem $mem > /dev/null
      if complete $nm $seed; then
        echo "$(date '+%m-%d %H:%M') finished (result files exist): $log" >> $Q
      elif grep -aq "out of memory" "results/$log"; then
        echo "$(date '+%m-%d %H:%M') out of memory under cap $mem, moved to the solo list: $log" >> $Q
        echo "$nm $seed" >> results/stage23_solo.txt
        break
      else
        echo "$(date '+%m-%d %H:%M') ended without result files (killed?), will start again: $log" >> $Q
      fi
    done
  done
}
case $1 in
  lane) shift; lane "$@" ;;
  all)
    until [ -f results/stage23_done_1 ]; do sleep 30; done   # the first queue's last job (perm seed 11) is still running
    rm -f results/stage23_solo.txt
    FREE_MB=8000 WAIT_S=10 bash stage23_rerun.sh lane 0.32 "sw 9" "ad 9" "ad 12" &
    FREE_MB=8000 WAIT_S=13 bash stage23_rerun.sh lane 0.32 "sw 12" "sw 10" "ad 10" &
    wait
    if [ -f results/stage23_solo.txt ]; then
      mapfile -t solo < results/stage23_solo.txt
      FREE_MB=4000 WAIT_S=10 bash stage23_rerun.sh lane 0.4 "${solo[@]}"
    fi
    date '+%m-%d %H:%M' > results/stage23_rerun_done ;;
esac
