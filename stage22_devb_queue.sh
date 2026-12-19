#!/bin/bash
# Stage 22 development: both groups snapped on the two seen models that got a second group (tests the driver end to end).
cd "D:/Pycharm Project/fastweight_control" || exit 1
SKIP_V2=1 FREE_MB=12000 bash stage22_queue.sh dev "sw 7" "sw 6"
