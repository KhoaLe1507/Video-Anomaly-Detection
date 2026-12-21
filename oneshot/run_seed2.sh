#!/bin/bash
# After memory arm 2 (tmux eval_b) ends on GPU 1: run A with seed 43 (oneshot/configs/dota_cap_s2.yaml). Usage: ./oneshot/run_seed2.sh 1
cd "$(dirname "$0")/.."
G=${1:-1}; L=outputs/oneshot/logs/seed2.out
while tmux has-session -t eval_b 2>/dev/null; do sleep 60; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)" -gt 1000 ]; do sleep 60; done
echo "[seed2] start | $(date '+%F %T')" >> $L
export CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for i in 1 2 3 4 5 6; do
  R=""; [ -f outputs/oneshot/dota_cap_s2/checkpoints/last.pth ] && R="--resume"
  python -m oneshot.train --config oneshot/configs/dota_cap_s2.yaml $R >> $L 2>&1 && break
  echo "[seed2] crashed, retry $i | $(date '+%F %T')" >> $L; sleep 30
done
echo "[seed2] end | $(date '+%F %T')" >> $L
