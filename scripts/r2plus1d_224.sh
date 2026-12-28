#!/usr/bin/env bash
# R(2+1)D-18 at 224 px from random weights. Never scores the test split.
#   bash scripts/r2plus1d_224.sh cache      # resize the DoTA frames to 256x256 (about 94 GB, resumable)
#   bash scripts/r2plus1d_224.sh cache_jpeg # the same frames as JPEG, straight from the zip (about 14 GB, resumable)
#   bash scripts/r2plus1d_224.sh bench      # speed and memory, a few minutes; read it before training
#   bash scripts/r2plus1d_224.sh train      # train, or continue an interrupted run; use tmux
#   bash scripts/r2plus1d_224.sh compare    # validation: 112 px baseline against this run
# Environment: GPUS (default: all visible), WORKERS (data workers per GPU, default 12), EXTRA (more --set overrides), BENCH_BS (default "16 24")
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/r2plus1d_224.yaml; OUT=outputs/r2plus1d_224; CACHE=data/DoTA/cache_256
WORKERS=${WORKERS:-12}
gpus() { echo "${GPUS:-$(python -c 'import torch; print(torch.cuda.device_count())')}"; }
need_cache() { [ -f $CACHE/index.json ] || { echo "$CACHE is missing or incomplete: run 'cache' first"; exit 1; }; }
case ${1:-} in
  cache)
    [ -d data/DoTA/dota/frames ] || { echo "data/DoTA/dota/frames missing: see README.md, step 1"; exit 1; }
    mkdir -p $CACHE
    have=$(du -s --block-size=1G $CACHE | cut -f1); free=$(df --output=avail --block-size=1G $CACHE | tail -1 | tr -d ' ')
    echo "cache so far ${have} GiB, free ${free} GiB"
    [ $((have + free)) -ge 100 ] || { echo "not enough disk space: about 88 GiB plus a margin is needed"; exit 1; }
    python tools/build_cache.py --out $CACHE --size 256 --workers "$(nproc)"
    python tools/check_cache.py $CACHE ;;
  cache_jpeg)
    python tools/build_jpeg_cache.py --out $CACHE --size 256 --workers "$(nproc)"
    python tools/check_cache.py $CACHE ;;
  bench)
    need_cache; N=$(gpus)
    for bs in ${BENCH_BS:-16 24}; do
      torchrun --standalone --nproc_per_node="$N" -m src.preflight --config $CFG --mode bench --bs $bs --steps 100 --warmup 20 --workers "$WORKERS" \
        || echo "batch $bs failed (out of memory?)"
    done
    python - <<'P'
import json
for k, r in json.load(open("outputs/r2plus1d_224/reports/preflight.json")).items():
    if k.startswith("bench"):
        print(f"{k}: {r['clips_per_s_global']:.0f} clips/s, {300928 / r['clips_per_s_global'] / 3600:.2f} h per training epoch, "
              f"peak {r['peak_reserved_gib']:.1f} GiB, waiting for data {100 * r['data_wait_frac_rank0']:.0f}%")
P
    ;;
  train)
    need_cache; N=$(gpus); [ $((8 % N)) = 0 ] || { echo "GPUS must divide 8"; exit 1; }
    torchrun --standalone --nproc_per_node="$N" -m src.train --config $CFG --resume \
      --set train.gradient_accumulation=$((8 / N)) data.num_workers="$WORKERS" ${EXTRA:-} ;;
  compare)
    python tools/compare_runs.py outputs/r2plus1d_scratch/predictions/validation/validation_predictions_best.csv.gz \
      $OUT/predictions/validation/validation_predictions_best.csv.gz ;;
  *) sed -n 2,9p "$0"; exit 1 ;;
esac
