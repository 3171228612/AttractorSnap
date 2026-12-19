#!/bin/bash
# stage 20 step 3 (post hoc diagnostic): swap seed 4, the 3 state heads, snap position k = 1..9 and K = 1024.
# Runs next to the two training queues (third GPU job), so it waits only for 11 GB of used memory.
cd "D:/Pycharm Project/fastweight_control" || exit 1
B="stage19d_groups.py 4 --name sw --task swap --heads L14H7 L16H0 L17H2 --only-heads --out-tag _pos"
jobs=()
for k in 9 5 1 2 3 4 6 7 8; do jobs+=("stage20sw_pos_s4_k$k.txt $B --offset $k"); done
jobs+=("stage20sw_pos_s4_K1024.txt $B --offset 9 --K 1024 --fit-seqs 512")
FREE_MB=11000 WAIT_S=5 bash wsl_when_free.sh "${jobs[@]}"
date '+%m-%d %H:%M' > results/stage20c_done
