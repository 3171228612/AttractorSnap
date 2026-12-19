#!/bin/bash
# stage 20 step 5, supplement (development on the old models): heads that nearly tie in the last greedy round are added. Criteria only.
cd "D:/Pycharm Project/fastweight_control" || exit 1
SW="--name sw --task swap"; K="--K 1024 --fit-seqs 512"
jobs=()
add() { local n=$1 s=$2 t=$3; shift 3
  jobs+=("stage20dev_$n.txt stage19d_groups.py $s $t --heads $* --only-heads $EXTRA --out-tag _dev_$n"); }
EXTRA="--at cmd $K"
add sw3t_cmd_K1024 3 "$SW" L13H7 L16H4 L16H7 L17H0
EXTRA="--at eq $K"
add sw3t_eq_K1024 3 "$SW" L13H7 L16H4 L16H7 L17H0
add sw4t_eq_K1024 4 "$SW" L13H3 L14H7 L16H0 L17H2
add sw1n_eq_K1024 1 "$SW" L15H0 L15H7 L16H1 L17H7
printf '%s\n' "${jobs[@]}" > results/stage20f_jobs.txt
FREE_MB=9000 WAIT_S=20 bash wsl_when_free.sh "${jobs[@]}"
date '+%m-%d %H:%M' > results/stage20f_done
