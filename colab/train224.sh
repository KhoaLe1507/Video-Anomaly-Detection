#!/usr/bin/env bash
# Runs ON the Colab A100 VM:  python colab/run_in_kernel.py colab/train224.sh train224.log   (releases the VM itself when done or failed)
# Restores cache_256, short bench, trains or continues R(2+1)D-18 at 224 px. No test scoring. Log: VAD/outputs/r2plus1d_224/console.log
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=/content/drive/MyDrive/VAD/outputs/r2plus1d_224; mkdir -p $OUT
exec > >(tee -a $OUT/console.log) 2>&1
echo "== $(date -u) commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | grep A100 || { echo "not an A100: change the runtime type"; exit 1; }
CACHE_SIZE=256 bash colab/bootstrap.sh
export WORKERS=$(( $(nproc) - 2 ))
P=outputs/r2plus1d_224/reports/preflight.json
# 64 clips keep BatchNorm as in the 112 px run; 32 if they do not fit. The global batch stays 128.
BENCH_BS="64 32" bash scripts/r2plus1d_224.sh bench
cp $P $OUT/preflight_a100.json
BS=$(python - $P <<'E'
import json, sys
d = json.load(open(sys.argv[1])); r = {v["bs_per_gpu"]: v for k, v in d.items() if k.startswith("bench")}
print(64 if 64 in r and r[64]["peak_reserved_gib"] < 36 else 32)
E
)
prev=$OUT/config.yaml; [ -f $prev ] && BS=$(python -c "import yaml; print(yaml.safe_load(open('$prev'))['train']['batch_size_per_gpu'])")   # a resumed run keeps its batch
echo "== batch $BS x $((128 / BS))"
EXTRA="output_dir=$OUT train.batch_size_per_gpu=$BS train.gradient_accumulation=$((128 / BS)) eval.batch_size_per_gpu=128" bash scripts/r2plus1d_224.sh train
python tools/compare_runs.py outputs/r2plus1d_scratch/predictions/validation/validation_predictions_best.csv.gz \
  $OUT/predictions/validation/validation_predictions_best.csv.gz | tee $OUT/reports/compare_112_val.txt
