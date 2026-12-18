#!/usr/bin/env bash
# Download the per-frame test scores released by VAD-JEPA (about 16 MB) that memory_gain.py and paired.py read.
#   bash docs/memory_gain/scripts/fetch_hf_scores.sh [folder]
# Open them only with the restricted unpickler in memory_gain.py: they are third-party pickles.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=${1:-outputs/external/memory_gain/hf_eval}; mkdir -p "$D"
B=https://huggingface.co/Anshler/vad-jepa/resolve/main
for r in linear_probe_VCL_8:150 v1_VCL_8:80 v1_VCL_64:20 slotssm_VCL_64:30 sparse_slotssm_VCL_64:20 sparse_slotssm_topk_4_VCL_64:20; do
  n=vjepa_${r%%:*}_NF_4_finetuned
  curl -sSfL "$B/$n/eval/results-${r##*:}.pkl" -o "$D/$n.pkl"; echo "ok $n"
done
