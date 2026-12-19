#!/bin/bash
# Stage 23: control "longer training" on the eight models of seeds 9-12, two queues side by side. Usage: bash stage23_queue.sh 1|2
cd "D:/Pycharm Project/fastweight_control" || exit 1
j() { local t="--name sw --task swap"; [ "$1" = ad ] && t="--name ad --task perm"; echo "stage23$1_long_s$2.txt stage23_longer.py $2 $t"; }
case $1 in
  1) FREE_MB=8000 WAIT_S=10 bash wsl_when_free.sh "$(j sw 9)" "$(j ad 9)" "$(j sw 11)" "$(j ad 11)" ;;
  2) FREE_MB=8000 WAIT_S=13 bash wsl_when_free.sh "$(j sw 10)" "$(j ad 10)" "$(j sw 12)" "$(j ad 12)" ;;
esac
date '+%m-%d %H:%M' > results/stage23_done_$1
