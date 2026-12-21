#!/usr/bin/env bash
# Train one config (resumes by itself if it was interrupted), then score it on VALIDATION. Never touches the test split.
#   bash movad_scratch/run.sh 1_hybrid
#   NAME=2_lstm_conv INIT=1_conv bash movad_scratch/run.sh 2_lstm "model.stages=[conv,conv,conv,conv]"
# Environment:
#   OUT_ROOT  where runs are written (default outputs/movad_scratch; on Colab: /content/drive/MyDrive/VAD/outputs/movad_scratch)
#   NAME      run folder name (default: the config name)
#   INIT      name of the earlier run to start from (default: the one in the config)
# Further arguments are config overrides.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?usage: run.sh <config name> [key=value ...]}; shift
ROOT=${OUT_ROOT:-outputs/movad_scratch}
OUT=$ROOT/${NAME:-$CFG}
case $CFG in
  2_*_v2*|2_*_60|2_slots_orig*) INIT=${INIT:-1_hybrid_more} ;;
  2_*) INIT=${INIT:-1_hybrid} ;;
  3_*) INIT=${INIT:-2_lstm} ;;
esac
SET=("output_dir=$OUT" "$@")
[ -n "${INIT:-}" ] && SET+=("train.init=$ROOT/$INIT/checkpoints/best.pth")
python -m movad_scratch.train --config "movad_scratch/configs/$CFG.yaml" --resume --set "${SET[@]}"
python -m movad_scratch.train --config "$OUT/config.yaml" --eval val
