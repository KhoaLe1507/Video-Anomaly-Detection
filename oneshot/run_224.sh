#!/bin/bash
# Run A and R(2+1)D-18 at 224 px from random weights (oneshot/configs/dota_cap_224.yaml, r2p1d_cap_224.yaml). Validation only.
#   ./oneshot/run_224.sh cache          # 256 px frames of DoTA and CAP-DATA; resumable
#   ./oneshot/run_224.sh check          # are they complete?
#   ./oneshot/run_224.sh bench <gpu>    # speed and memory of both models, a few minutes
#   ./oneshot/run_224.sh a <gpu>        # train run A 224, or continue it; use tmux
#   ./oneshot/run_224.sh r2p1d <gpu>    # train R(2+1)D 224, or continue it; use tmux
cd "$(dirname "$0")/.." || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
check() { python tools/check_cache.py data/DoTA/cache_256 && python tools/build_cap_cache.py check --out data/CAP --size 256; }
case ${1:-} in
  cache)
    set -eo pipefail; mkdir -p data/CAP/logs
    if ! python tools/check_cache.py data/DoTA/cache_256; then
      [ -f data/DoTA/raw/dota-dataset.zip ] || { echo "data/DoTA/raw/dota-dataset.zip is missing: docs/DATA.md, 4.1 (download and verify)"; exit 1; }
      python tools/build_jpeg_cache.py --out data/DoTA/cache_256 --size 256 --workers "$(nproc)"
    fi
    [ -f data/CAP/index.json ] || python tools/data_manifest.py restore-cap
    pids=(); for g in 1-10 11 12-42 43 44-62; do python tools/build_cap_cache.py stream --out data/CAP --group $g --size 256 > data/CAP/logs/${g}_256.log 2>&1 & pids+=($!); done
    for p in "${pids[@]}"; do wait "$p" || echo "a CAP group failed: see data/CAP/logs/*_256.log, then run this command again"; done
    tail -qn 1 data/CAP/logs/*_256.log; check ;;
  check) check ;;
  bench)
    export CUDA_VISIBLE_DEVICES=${2:?gpu}
    for n in dota_cap_224 r2p1d_cap_224; do echo "== $n"; python -m oneshot.train --config oneshot/configs/$n.yaml --bench; done ;;
  a|r2p1d)
    export CUDA_VISIBLE_DEVICES=${2:?gpu}; N=dota_cap_224; [ "$1" = r2p1d ] && N=r2p1d_cap_224
    check || exit 1
    mkdir -p outputs/oneshot/logs; L=outputs/oneshot/logs/$N.out
    for i in 1 2 3 4 5 6; do
      R=""; [ -f outputs/oneshot/$N/checkpoints/last.pth ] && R="--resume"
      echo "[$N] start $i | $(date '+%F %T')" >> $L
      python -m oneshot.train --config oneshot/configs/$N.yaml $R >> $L 2>&1 && break
      echo "[$N] crashed | $(date '+%F %T')" >> $L; sleep 30
    done
    echo "[$N] end | $(date '+%F %T')" >> $L ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
