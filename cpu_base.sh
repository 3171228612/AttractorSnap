#!/bin/bash
# Stage 17: base models trained on the CPU (the GPU is used by another job). Same settings as on the GPU;
# only the training-length evaluation is run here (the long evaluations are done later by the pipeline).
# Usage: bash cpu_base.sh <threads> <variant>:<n_var>:<seed> ...
cd "D:/Pycharm Project/fastweight_control" || exit 1
export OMP_NUM_THREADS=$1 MKL_NUM_THREADS=$1
shift
for spec in "$@"; do
  IFS=: read -r V NV S <<< "$spec"
  if [ ! -f "results/stage13_${V}_s${S}.json" ]; then
    python stage13_repl.py --level B --run "${V}:${S}" --n-var "$NV" --train-len 512 --batch 64 --steps 3000 --device cpu --eval-lengths 512 > "results/stage17_cpu_${V}_s${S}.txt" 2>&1
  fi
  python -c "
import json; r=json.load(open('results/stage13_${V}_s${S}.json',encoding='utf-8')); print('${V} seed ${S}: in range var', round(r['eval']['512']['var_acc'],4), 'reg', round(r['eval']['512']['reg_acc'],4), 'train', r['train_seconds'], 's')"
done
