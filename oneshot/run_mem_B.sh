#!/usr/bin/env bash
# Run B + SG-SlotSSM, stage 1 (as run A's best memory): features of the frozen run B encoder, then the memory. GPU 0.
set -e
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
log=outputs/oneshot/mem/logs/mem_B.out
echo "[mem_B] extract start | $(date '+%F %T')" >> $log
python -m oneshot.mem_train extract --config oneshot/configs/mem_base_B.yaml >> $log 2>&1
echo "[mem_B] stage 1 start | $(date '+%F %T')" >> $log
python -m oneshot.mem_train stage1 --config oneshot/configs/mem_s1_B.yaml >> $log 2>&1
echo "[mem_B] done | $(date '+%F %T')" >> $log
