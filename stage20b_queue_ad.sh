#!/bin/bash
# stage 20 step 2 (post hoc diagnostic), permutation models: forced single head on seeds 1-3, single-head transplant scan on all
cd "/d/Pycharm Project/fastweight_control"
P="stage19d_groups.py"
AD="--name ad --task perm --at eq --long 256 --lengths 64 128 256 512 1024"
FREE_MB=9000 WAIT_S=10 bash wsl_when_free.sh \
  "stage20ad_oracle_s1.txt $P 1 $AD --heads L16H3 --scan --grid selected --out-tag _oracle" \
  "stage20ad_oracle_s2.txt $P 2 $AD --heads L12H1 --scan --grid selected --out-tag _oracle" \
  "stage20ad_oracle_s3.txt $P 3 $AD --heads L16H1 --scan --grid selected --out-tag _oracle" \
  "stage20ad_scan_s0.txt $P 0 $AD --scan --out-tag _scan" \
  "stage20ad_scan_s4.txt $P 4 $AD --scan --out-tag _scan"
date "+%m-%d %H:%M" > results/stage20b_ad_done
