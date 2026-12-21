#!/usr/bin/env bash
# resume_loop.sh <gpu> <config name>: resumes a run from its last epoch; after a crash (e.g. driver timeout, Xid 8) tries again, at most 5 times
cd "$(dirname "$0")/.."; export CUDA_VISIBLE_DEVICES=$1; L=outputs/oneshot/logs/$2.out
for k in 1 2 3 4 5 6; do
  echo "[resume_loop] start $k $(date)" >> "$L"
  python -m oneshot.train --config "oneshot/configs/$2.yaml" --resume >> "$L" 2>&1 && exit 0
  echo "[resume_loop] crashed $(date)" >> "$L"; sleep 60
done
