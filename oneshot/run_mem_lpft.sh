#!/usr/bin/env bash
# run_mem_lpft.sh <gpu> [stage-2 epochs]: arm 1. Waits for a free GPU, then: features of the frozen run-A encoder -> stage 1 (small SG-SlotSSM,
# clips of 64 and 128 frames) -> the one with the better val pm_auc -> stage 2 (resumes after a crash) -> controls on the stored features
# (SG-SlotSSM at VAD-JEPA's size, LSTM). Finished steps are skipped, so the script can simply be started again.
set -u
cd "$(dirname "$0")/.."; export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=outputs/oneshot/mem; LOG=$O/logs; mkdir -p "$LOG"; EP=${2:+train.epochs=$2}
say(){ echo "[arm1] $* | $(date '+%F %T')" | tee -a "$LOG/arm1.out"; }
while [ "$(nvidia-smi --id="$1" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 14500 ]; do sleep 60; done
say "GPU $1 free"
if [ ! -f data/oneshot_mem/feats_A2/done.json ]; then
  say "extract"; python -m oneshot.mem_train extract --config oneshot/configs/mem_base.yaml >> "$LOG/extract.out" 2>&1 || { say "extract FAILED"; exit 1; }
fi
s1(){  # s1 <name> <--set ...>: one stage-1 run, started again from scratch if it did not finish
  local d=$O/$1; shift
  [ -f "$d/reports/done.json" ] && return 0
  rm -rf "$d"; say "stage 1 $d"
  python -m oneshot.mem_train stage1 --config oneshot/configs/mem_s1.yaml --set output_dir="$d" "$@" >> "$LOG/stage1.out" 2>&1 || { say "stage 1 $d FAILED"; exit 1; }
}
s1 s1_small_L64 clip.len=64
s1 s1_small_L128 clip.len=128
python -m oneshot.mem_train pick --runs $O/s1_small_L64 $O/s1_small_L128 --out $O/s1_choice.json >> "$LOG/arm1.out" 2>&1 || exit 1
for k in 1 2 3 4 5 6; do
  say "stage 2 (lpft) start $k"
  python -m oneshot.mem_train stage2 --config oneshot/configs/mem_lpft.yaml --resume ${EP:+--set $EP} >> "$LOG/lpft.out" 2>&1 && { say "stage 2 done"; break; }
  say "stage 2 crashed"; sleep 60
done
L=$(python -c "import json; print(json.load(open('$O/s1_choice.json'))['L'])")
s1 s1_full_L$L clip.len=$L memory.slot_dim=512 memory.blocks=4 memory.d_state=128 memory.latent=1024
s1 s1_lstm_L$L clip.len=$L 'memory={kind: lstm, dim: 256, hidden: 256, layers: 2, dropout: 0.3}'
say "arm 1 finished"
