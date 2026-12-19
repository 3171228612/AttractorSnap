#!/bin/bash
# Stage 22: the frozen pipeline v3 on seeds 9-12, three queues side by side. Usage: bash stage22_run.sh 1|2|3
# Queue 1 starts at once (two trainings still on the GPU), queue 2 waits for the swap trainings, queue 3 for both.
cd "D:/Pycharm Project/fastweight_control" || exit 1
case $1 in
  1) FREE_MB=12000 bash stage22_queue.sh 1 "sw 9" "ad 9" "sw 11" ;;
  2) until [ -f results/stage22_train_sw_done ]; do sleep 30; done
     FREE_MB=9500 bash stage22_queue.sh 2 "sw 10" "ad 10" "ad 11" ;;
  3) until [ -f results/stage22_train_sw_done ] && [ -f results/stage22_train_ad_done ]; do sleep 30; done
     FREE_MB=8000 bash stage22_queue.sh 3 "sw 12" "ad 12" ;;
esac
