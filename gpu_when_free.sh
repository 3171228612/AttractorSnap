#!/bin/bash
# Stage 17, GPU steps: run them only while no other job uses the GPU, one process at a time.
# - starts a seed when total VRAM has been below 3 GB and no E:\project4 job has been running for 5 minutes,
#   and the seed's base model (trained on the CPU by cpu_base.sh) exists;
# - if total VRAM passes 13 GB while a step runs, stops MY GPU processes only (stage13/15/16/17 without
#   "--device cpu") and goes back to waiting; the interrupted step is redone from its start.
# Usage: bash gpu_when_free.sh <variant> <n_var> "<extra driver options>" <seed> [<seed> ...]
cd "D:/Pycharm Project/fastweight_control" || exit 1
V=$1; NV=$2; EXTRA=$3; shift 3
LOG=results/stage17_gpu_${V}.log
cmds() { powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object -ExpandProperty CommandLine) -join ' | '"; }
others() { cmds | grep -q "project4\|run_experiments"; }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r'; }
kill_mine() { powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'stage1[3567]' -and \$_.CommandLine -notmatch '--device cpu' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"; }
for seed in "$@"; do
  while true; do
    # NOWAIT_BASE=1: the base model is trained on the GPU by the driver itself
    if [ -z "$NOWAIT_BASE" ]; then while [ ! -f "results/stage13_${V}_s${seed}.json" ]; do sleep 60; done; fi
    n=0
    while [ $n -lt 5 ]; do
      v=$(vram)
      if [ -n "$v" ] && [ "$v" -lt 3000 ] && ! others; then n=$((n + 1)); else n=0; fi
      sleep 60
    done
    echo "$(date '+%m-%d %H:%M') GPU free, seed $seed starts" >> "$LOG"
    python stage17_robust.py "$seed" --variant "$V" --n-var "$NV" $EXTRA >> "results/stage17_${V}.txt" 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
      v=$(vram)
      if [ -n "$v" ] && [ "$v" -gt 13000 ]; then
        kill_mine
        echo "$(date '+%m-%d %H:%M') VRAM $v MiB, stopped my GPU processes (seed $seed)" >> "$LOG"
        break
      fi
      sleep 20
    done
    wait $pid
    rc=$?
    if [ $rc -eq 0 ]; then echo "$(date '+%m-%d %H:%M') seed $seed done" >> "$LOG"; break; fi
  done
done
echo "$(date '+%m-%d %H:%M') all seeds done" >> "$LOG"
python stage17_robust.py --summary "$@" --variant "$V"
