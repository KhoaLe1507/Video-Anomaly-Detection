#!/bin/bash
# Kinetics control. Usage: ./oneshot/run_control.sh <gpu> [control_r2p1d_k400 | control_r2p1d_k400_lr1e-4]
cd "$(dirname "$0")/.."
N=${2:-control_r2p1d_k400}; mkdir -p outputs/oneshot/logs; L=outputs/oneshot/logs/$N.out
export CUDA_VISIBLE_DEVICES=${1:?gpu} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for i in 1 2 3 4 5 6; do
  R=""; [ -f "outputs/oneshot/$N/checkpoints/last.pth" ] && R="--resume"
  echo "[control] start $i | $(date '+%F %T')" >> "$L"
  python -m oneshot.train --config "oneshot/configs/$N.yaml" $R >> "$L" 2>&1 && break
  echo "[control] crashed | $(date '+%F %T')" >> "$L"; sleep 30
done
echo "[control] end | $(date '+%F %T')" >> "$L"
