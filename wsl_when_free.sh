#!/bin/bash
# Queue for the WSL (official flash-linear-attention) jobs of stage 18: each job starts only when total VRAM has
# been below FREE_MB (default 4000) MiB for 5 checks WAIT_S (default 60) seconds apart, runs under guard_wsl.sh (which stops it above 13.5 GB), and is started again
# later if it was stopped. Training resumes from its checkpoint.
# Usage: bash wsl_when_free.sh "<log name> <script.py> [args]" ["<log name> <script.py> [args]" ...]
cd "D:/Pycharm Project/fastweight_control" || exit 1
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r'; }
for job in "$@"; do
  set -- $job
  log=$1
  while true; do
    n=0
    while [ $n -lt 5 ]; do
      v=$(vram)
      if [ -n "$v" ] && [ "$v" -lt "${FREE_MB:-4000}" ]; then n=$((n + 1)); else n=0; fi
      sleep "${WAIT_S:-60}"
    done
    echo "$(date '+%m-%d %H:%M') start: $job" >> results/stage18_queue.log
    [ -f "results/$log" ] && cat "results/$log" >> "results/$log.earlier"
    bash guard_wsl.sh $job > /dev/null
    if tail -n 2 "results/$log" | grep -q "stopped my WSL process"; then
      echo "$(date '+%m-%d %H:%M') stopped by the memory guard, will retry: $job" >> results/stage18_queue.log
    else
      echo "$(date '+%m-%d %H:%M') finished: $job" >> results/stage18_queue.log
      break
    fi
  done
done
