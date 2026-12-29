#!/usr/bin/env bash
# Runs ON a Colab GPU VM (40 GB):  python colab/run_in_kernel.py colab/oneshot224_a.sh a224.log        run A at 224 px (or continue it)
#                                  python colab/run_in_kernel.py colab/oneshot224_r2p1d.sh r224.log    R(2+1)D-18 at 224 px (or continue it)
# Restores both caches, measures speed and memory, trains; checkpoints and log on Drive VAD/outputs/oneshot/<name>. Validation only.
# The VM is released at the end or on failure. BatchNorm sees 32 (run A) and 16 (R(2+1)D) windows: half of the 112 px runs in both.
set -euo pipefail
cd "$(dirname "$0")/.."
N=${1:?config name}; ACC=${2:?accumulate}
D=/content/drive/MyDrive/VAD; OUT=$D/outputs/oneshot/$N; mkdir -p "$OUT"
exec > >(tee -a "$OUT/console.log") 2>&1
echo "== $(date -u) commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge 39000 ] || { echo "a GPU with 40 GB is needed"; exit 1; }
[ -f $D/data/cap_256.ok ] || { echo "cap_256 is missing or incomplete on Drive: run colab/setup_data224.sh first"; exit 1; }
CACHE_SIZE=256 bash colab/bootstrap.sh
python tools/data_manifest.py restore-cap
[ -d data/CAP/frames_256 ] || for t in $D/data/cap_256.*.tar; do tar -xf "$t" -C data/CAP; done
python tools/build_cap_cache.py check --out data/CAP --size 256
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SET="data.num_workers=$(( $(nproc) > 4 ? $(nproc) - 2 : 2 )) train.accumulate=$ACC"
run() { python -m oneshot.train --config "oneshot/configs/$N.yaml" "$@"; }
[ -f "$OUT/checkpoints/last.pth" ] || run --bench --set $SET
for i in 1 2 3; do
  R=""; [ -f "$OUT/checkpoints/last.pth" ] && R="--resume"
  run $R --set $SET output_dir="$OUT" && break
  echo "crashed, try $i"; [ -f "$OUT/checkpoints/last.pth" ] || exit 1; sleep 20
done
echo "== end $(date -u)"
