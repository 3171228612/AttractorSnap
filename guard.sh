#!/bin/bash
# Runs one command (a python script of this project) and stops MY GPU processes of this project if total
# VRAM passes 13 GB (another job needs the card). Usage: bash guard.sh python stage17b_testtime.py ...
cd "D:/Pycharm Project/fastweight_control" || exit 1
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r'; }
kill_mine() { powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'stage1[3567]' -and \$_.CommandLine -notmatch '--device cpu' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"; }
"$@" &
pid=$!
while kill -0 $pid 2>/dev/null; do
  v=$(vram)
  if [ -n "$v" ] && [ "$v" -gt 13000 ]; then kill_mine; echo "VRAM $v MiB: stopped my GPU processes"; break; fi
  sleep 15
done
wait $pid
