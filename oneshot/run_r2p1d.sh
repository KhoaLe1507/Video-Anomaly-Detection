#!/bin/bash
# R(2+1)D-18 with run A's recipe (oneshot/configs/r2p1d_cap.yaml). Usage: ./oneshot/run_r2p1d.sh 0
cd "$(dirname "$0")/.."
G=${1:-0}; L=outputs/oneshot/logs/r2p1d_cap.out
echo "[r2p1d] start | $(date '+%F %T')" >> $L
export CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for i in 1 2 3 4 5 6; do
  R=""; [ -f outputs/oneshot/r2p1d_cap/checkpoints/last.pth ] && R="--resume"
  python -m oneshot.train --config oneshot/configs/r2p1d_cap.yaml $R >> $L 2>&1 && break
  echo "[r2p1d] crashed, retry $i | $(date '+%F %T')" >> $L; sleep 30
done
echo "[r2p1d] end | $(date '+%F %T')" >> $L
