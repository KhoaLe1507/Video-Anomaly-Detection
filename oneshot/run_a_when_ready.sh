#!/usr/bin/env bash
# Waits for the CAP-DATA download (tmux session `capdata`), then filters it and trains run A. Stops with a message instead of training on incomplete data.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${1:-1}
while tmux has-session -t capdata 2>/dev/null; do sleep 20; done
for g in 1-10 11 12-42 43 44-62; do [ -e "data/CAP/done_$g" ] || { echo "STOPPED: group $g is not complete"; exit 1; }; done
[ -e data/CAP/matches.json ] || python tools/build_cap_cache.py match --out data/CAP
[ -e data/CAP/sequences.json ] || python tools/build_cap_cache.py sequences --out data/CAP
python tools/build_cap_cache.py index --out data/CAP
python -c "import json; n=json.load(open('data/CAP/report.json'))['used']; assert n >= 2000, f'STOPPED: only {n} clips left'"
# the run needs 12.9 GB: wait until other programs have left the GPU
until [ "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 14500 ]; do sleep 15; done
python -m oneshot.train --config oneshot/configs/dota_cap.yaml --resume
