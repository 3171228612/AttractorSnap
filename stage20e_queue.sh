#!/bin/bash
# stage 20 step 5 (development on the old models): number of codewords, position, tied heads. Criteria only.
cd "D:/Pycharm Project/fastweight_control" || exit 1
SW="--name sw --task swap"; AD="--name ad --task perm --long 256"; K="--K 1024 --fit-seqs 512"
jobs=()
add() { # log-suffix seed task-args heads... ; position and K come last in "$EXTRA"
  local n=$1 s=$2 t=$3; shift 3
  jobs+=("stage20dev_$n.txt stage19d_groups.py $s $t --heads $* --only-heads $EXTRA --out-tag _dev_$n")
}
EXTRA="--at eq $K"
add sw1_eq_K1024 1 "$SW" L15H0 L16H1
add sw3_eq_K1024 3 "$SW" L13H7 L16H4 L17H0
add ad0_eq_K1024 0 "$AD" L13H4
EXTRA="--at cmd"
add sw3_cmd_K256 3 "$SW" L13H7 L16H4 L17H0
add sw1_cmd_K256 1 "$SW" L15H0 L16H1
EXTRA="--at eq"
add sw1t_eq_K256 1 "$SW" L15H0 L16H1 L17H7
add sw1b_eq_K256 1 "$SW" L15H0 L17H7
add sw0t_eq_K256 0 "$SW" L10H6 L12H6 L12H7 L14H6
add ad4t_eq_K256 4 "$AD" L13H5 L14H5 L17H2
EXTRA="--at eq $K"
add sw0_eq_K1024 0 "$SW" L10H6 L12H7 L14H6
add sw2_eq_K1024 2 "$SW" L13H7 L17H1
add sw4_eq_K1024 4 "$SW" L14H7 L16H0 L17H2
add ad1_eq_K1024 1 "$AD" L16H3
add ad2_eq_K1024 2 "$AD" L12H1
add ad3_eq_K1024 3 "$AD" L16H1
add ad4_eq_K1024 4 "$AD" L13H5 L17H2
add sw1t_eq_K1024 1 "$SW" L15H0 L16H1 L17H7
add sw0t_eq_K1024 0 "$SW" L10H6 L12H6 L12H7 L14H6
add ad4t_eq_K1024 4 "$AD" L13H5 L14H5 L17H2
EXTRA="--at cmd $K"
add sw3_cmd_K1024 3 "$SW" L13H7 L16H4 L17H0
add sw1_cmd_K1024 1 "$SW" L15H0 L16H1
add sw0_cmd_K1024 0 "$SW" L10H6 L12H7 L14H6
add sw2_cmd_K1024 2 "$SW" L13H7 L17H1
EXTRA="--at cmd"
add sw0_cmd_K256 0 "$SW" L10H6 L12H7 L14H6
add sw2_cmd_K256 2 "$SW" L13H7 L17H1
printf '%s\n' "${jobs[@]}" > results/stage20e_jobs.txt
FREE_MB=11000 WAIT_S=5 bash wsl_when_free.sh "${jobs[@]}"
date '+%m-%d %H:%M' > results/stage20e_done
