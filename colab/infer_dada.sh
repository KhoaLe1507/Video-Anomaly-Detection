#!/usr/bin/env bash
# Runs ON the Colab GPU VM: restore the DADA-2000 TEST cache from Drive, score checkpoints trained on DoTA, release the VM.
#   bash colab/infer_dada.sh start                          # default: outputs/time_vad_scratch/encoder_full
#   bash colab/infer_dada.sh start NAME=PATH [NAME=PATH..]  # other checkpoints, e.g. movad=/content/drive/MyDrive/VAD/outputs/movad_scratch/2_lstm/checkpoints/best.pth
# Extra options for src.cross_eval: EXTRA="--limit 20". AUTO_STOP=0 keeps the VM. Results and log: Drive VAD/outputs/cross_dada
set -euo pipefail
cd "$(dirname "$0")/.."
V=/content/drive/MyDrive/VAD; OUT=$V/outputs/cross_dada; LOG=$OUT/console.log
[ -d "$V" ] || { echo "Drive not mounted"; exit 1; }
if [ "${1:-}" = start ]; then
  shift; [ $# -gt 0 ] || set -- "enc_full=$V/outputs/time_vad_scratch/encoder_full/checkpoints/best.pth"
  for j in "$@"; do [ -f "${j#*=}" ] || { echo "checkpoint not found: ${j#*=}"; exit 1; }; done
  [ -f $V/data/dada_cache_128_test.tar ] || [ -f data/DADA2000/.test_ready ] || { echo "no DADA cache on Drive: run colab/setup_dada.sh first"; exit 1; }
  tmux has-session -t dada 2>/dev/null && { echo "already running"; exit 1; }
  mkdir -p "$OUT"; q=$(printf '%q ' "$@")
  stop=""; [ "${AUTO_STOP:-1}" = 1 ] && stop="; python colab/stop_self.py 2>&1 | tee -a $LOG"
  tmux new-session -d -s dada "EXTRA='${EXTRA:-}' bash colab/infer_dada.sh work $q 2>&1 | tee -a $LOG$stop"
  echo "started: tmux session dada, log $LOG"; exit 0
fi
[ "${1:-}" = work ] || { echo "usage: infer_dada.sh start [NAME=PATH ...]"; exit 1; }
shift
trap 'rc=$?; [ $rc = 0 ] || echo "INFER_DADA FAILED rc=$rc"' EXIT
if [ ! -f data/DADA2000/.test_ready ]; then
  mkdir -p data/DADA2000; t0=$(date +%s)
  tar -xf $V/data/dada_cache_128_test.tar -C data/DADA2000; touch data/DADA2000/.test_ready
  echo "DADA test cache restored in $(( $(date +%s) - t0 ))s"
fi
n=(); c=(); for j in "$@"; do n+=("${j%%=*}"); c+=("${j#*=}"); done
# shellcheck disable=SC2086
python -m src.cross_eval --ckpt "${c[@]}" --names "${n[@]}" --out "$OUT" ${EXTRA:-}
