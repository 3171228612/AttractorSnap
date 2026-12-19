#!/bin/bash
# stage 20 step 5, second supplement (development on the old models): the perm models at the newline with 1024 codewords,
# and swap seed 4 there by --at cmd. Criteria only. Argument: a (first half) or b (second half).
cd "D:/Pycharm Project/fastweight_control" || exit 1
SW="--name sw --task swap"; AD="--name ad --task perm --long 256"; EXTRA="--at cmd --K 1024 --fit-seqs 512"
jobs=()
add() { local n=$1 s=$2 t=$3; shift 3
  jobs+=("stage20dev_$n.txt stage19d_groups.py $s $t --heads $* --only-heads $EXTRA --out-tag _dev_$n"); }
if [ "$1" = a ]; then
add ad0_cmd_K1024 0 "$AD" L13H4
add ad1_cmd_K1024 1 "$AD" L16H3
add ad2_cmd_K1024 2 "$AD" L12H1
else
add ad3_cmd_K1024 3 "$AD" L16H1
add ad4_cmd_K1024 4 "$AD" L13H5 L17H2
add sw4_cmd_K1024 4 "$SW" L14H7 L16H0 L17H2
fi
printf '%s\n' "${jobs[@]}" > results/stage20g_jobs_$1.txt
FREE_MB=9000 WAIT_S=20 bash wsl_when_free.sh "${jobs[@]}"
date '+%m-%d %H:%M' > results/stage20g_done_$1
