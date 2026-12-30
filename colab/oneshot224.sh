#!/usr/bin/env bash
# Runs ON a Colab A100 VM, as a cell of the Colab page:   bash colab/oneshot224_a.sh       run A at 224 px (or continue it)
#                                                         bash colab/oneshot224_r2p1d.sh   R(2+1)D-18 at 224 px (or continue it)
# Restores both 256 px caches, measures speed and memory, trains; checkpoints and log on Drive VAD/outputs/oneshot/<name>. Validation only.
# MAX_HOURS (default 10): the script ends that long after its start, so that compute units are left for the test scoring; run again to continue.
# The number of gradient parts is the smallest that fits in 40 GB (BatchNorm sees as many windows as possible); then the fastest way to compute the same
# gradients. The choice is kept when a run continues.
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s); N=${1:?config name}; shift; TRY="$*"
D=${VAD:-/content/drive/MyDrive/VAD}; OUT=$D/outputs/oneshot/$N; mkdir -p "$OUT"
exec > >(tee -a "$OUT/console.log") 2>&1
echo "== $(date -u) commit $(git rev-parse --short HEAD) | at most ${MAX_HOURS:=10} h"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge 39000 ] || { echo "a GPU with 40 GB is needed"; exit 1; }
[ -f $D/data/cap_256.ok ] || { echo "cap_256 is missing or incomplete on Drive: run colab/setup_data224.sh first"; exit 1; }
python tools/pick_checkpoint.py "$OUT" || exit 1                       # before the long restore: a damaged last.pth is replaced by its backup
CACHE_SIZE=256 bash colab/bootstrap.sh
python tools/data_manifest.py restore-cap
[ -d data/CAP/frames_256 ] || for t in $D/data/cap_256.*.tar; do tar -xf "$t" -C data/CAP; done
python tools/build_cap_cache.py check --out data/CAP --size 256
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
W=$(( $(nproc) > 4 ? $(nproc) - 2 : 2 ))
run() { python -m oneshot.train --config "oneshot/configs/$N.yaml" "$@"; }
SET=""
if [ -f "$OUT/checkpoints/last.pth" ]; then
  SET=$(python -c "import sys, yaml; c = yaml.safe_load(open(sys.argv[1])); print('train.accumulate=%s model.grad_checkpoint=%s' % (c['train']['accumulate'], str(c['model']['grad_checkpoint']).lower()))" "$OUT/config.yaml")
else
  for t in $TRY; do                                                  # <gradient parts>:<Swin blocks computed twice to save memory>, best first
    S="train.accumulate=${t%:*} model.grad_checkpoint=${t#*:}"; echo "== speed and memory, $S"
    if run --bench --set data.num_workers=$W $S 2>&1 | tee bench.log; then
      m=$(grep -o '"peak_mem_gib": [0-9]*' bench.log | grep -o '[0-9]*$' || echo 99)
      [ "$m" -lt 36 ] && { SET=$S; break; }
    fi
    echo "does not fit safely"
  done
fi
[ -n "$SET" ] || { echo "no setting fits"; exit 1; }
echo "== training, $SET"
for i in 1 2 3; do
  left=$(python -c "print(int($START + $MAX_HOURS * 3600 - $(date +%s)))"); [ "$left" -gt 60 ] || break
  python tools/pick_checkpoint.py "$OUT" || exit 1
  R=""; [ -f "$OUT/checkpoints/last.pth" ] && R="--resume"
  rc=0; timeout "$left" python -m oneshot.train --config "oneshot/configs/$N.yaml" $R --set data.num_workers=$W $SET output_dir="$OUT" || rc=$?
  [ $rc = 0 ] && { echo "== TRAINING FINISHED"; break; }
  [ $rc = 124 ] && { echo "== TIME LIMIT of $MAX_HOURS h: stopped, continues from the last finished epoch"; break; }
  echo "crashed (rc $rc), try $i"; [ -f "$OUT/checkpoints/last.pth" ] || exit 1; sleep 20
done
python - "$OUT/logs/epoch_metrics.csv" <<'E2' || true
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); c = ["epoch", "val_auc_movad", "val_pm_auc", "val_auc_t15", "elapsed_h"]
print(d[c].tail(12).to_string(index=False)); print("best epoch by val auc_movad:"); print(d.loc[[d.val_auc_movad.idxmax()], c].to_string(index=False))
E2
echo "== end $(date -u)"
