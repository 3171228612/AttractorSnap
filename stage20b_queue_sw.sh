#!/bin/bash
# stage 20 step 2 (post hoc diagnostic), swap models: forced heads on the failed seeds, single-head transplant scan on all
cd "/d/Pycharm Project/fastweight_control"
P="stage19d_groups.py"
SW="--name sw --task swap"
FREE_MB=9000 WAIT_S=10 bash wsl_when_free.sh \
  "stage20sw_oracle_s1.txt $P 1 $SW --heads L15H0 L17H7 --scan --grid selected --out-tag _oracle" \
  "stage20sw_oracle_s4.txt $P 4 $SW --heads L14H7 L16H0 L17H2 --scan --grid selected --out-tag _oracle" \
  "stage20sw_scan_s0.txt $P 0 $SW --scan --out-tag _scan" \
  "stage20sw_scan_s2.txt $P 2 $SW --scan --out-tag _scan" \
  "stage20sw_scan_s3.txt $P 3 $SW --scan --out-tag _scan"
date "+%m-%d %H:%M" > results/stage20b_sw_done
