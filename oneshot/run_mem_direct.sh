#!/usr/bin/env bash
# run_mem_direct.sh <gpu> [epochs]: arm 2, stage 2 straight from run A (memory from scratch). Waits for a free GPU; resumes after a crash.
set -u
cd "$(dirname "$0")/.."; export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=outputs/oneshot/mem; LOG=$O/logs; mkdir -p "$LOG"; EP=${2:+train.epochs=$2}
say(){ echo "[arm2] $* | $(date '+%F %T')" | tee -a "$LOG/arm2.out"; }
while [ "$(nvidia-smi --id="$1" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 14500 ]; do sleep 60; done
say "GPU $1 free"
for k in 1 2 3 4 5 6; do
  say "stage 2 (direct) start $k"
  python -m oneshot.mem_train stage2 --config oneshot/configs/mem_direct.yaml --resume ${EP:+--set $EP} >> "$LOG/direct.out" 2>&1 && { say "done"; exit 0; }
  say "crashed"; sleep 60
done
