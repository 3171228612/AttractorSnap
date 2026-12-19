#!/bin/bash
# Runs a python script of this project inside WSL (venv ~/fwc_venv, official flash-linear-attention) and stops
# it if total VRAM passes 13.5 GB (another job needs the card). Output goes to results/<log>.
# Usage: bash guard_wsl.sh <log name> <script.py> [args ...]
cd "D:/Pycharm Project/fastweight_control" || exit 1
LOG=$1; shift
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r'; }
wsl -d Ubuntu-22.04 -e bash -lc "cd '/mnt/d/Pycharm Project/fastweight_control' && ~/fwc_venv/bin/python -u $* > 'results/$LOG' 2>&1" &
pid=$!
while kill -0 $pid 2>/dev/null; do
  v=$(vram)
  if [ -n "$v" ] && [ "$v" -gt 13500 ]; then
    wsl -d Ubuntu-22.04 -e bash -lc "pkill -9 -f 'fwc_venv/bin/python'"
    echo "VRAM $v MiB: stopped my WSL process" | tee -a "results/$LOG"
    break
  fi
  sleep 10
done
wait $pid
