#!/usr/bin/env bash
# Runs ON the Colab VM. Idempotent: safe to run at the start of every session.
#   - checks GPU, installs the few missing tools (Colab already ships CUDA PyTorch: it is NOT reinstalled)
#   - fetches the official DoTA annotations/splits (small, from GitHub)
#   - restores the 128x128 frame cache from Drive to local SSD if it was built before
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
DRIVE=/content/drive/MyDrive/VAD
cd "$REPO"

echo "-- GPU / torch"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "no GPU (CPU runtime)"
python -c "import torch, torchvision; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| cuda', torch.version.cuda, '| available', torch.cuda.is_available())"

echo "-- tools"
command -v tmux >/dev/null || { apt-get -qq update && apt-get -qq install -y tmux >/dev/null; }
python -c "import kaggle" 2>/dev/null || pip install -q kaggle
python -c "import sklearn, pandas, matplotlib, yaml, PIL" && echo "python deps ok"

echo "-- official annotations"
if [ ! -f data/DoTA/dataset/train_split.txt ]; then
  tmp=$(mktemp -d)
  git clone -q --depth 1 https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly "$tmp/dota"
  mkdir -p data/DoTA/dataset && cp -r "$tmp/dota/dataset/." data/DoTA/dataset/
  (cd data/DoTA/dataset && unzip -qn DoTA_annotations.zip)
  rm -rf "$tmp"
fi
echo "annotations: $(ls data/DoTA/dataset/annotations | wc -l) json"

echo "-- frame cache"
if [ "${SKIP_DOTA_CACHE:-0}" = 1 ]; then
  echo "DoTA cache skipped (SKIP_DOTA_CACHE=1)"
elif [ "${CACHE_SIZE:-128}" != 128 ]; then        # sharded cache written by save_cache.sh with SHARDS=n
  C=cache_$CACHE_SIZE; n=$({ ls "$DRIVE/data/$C".*of*.tar 2>/dev/null || true; } | sed 's/.*of\([0-9]*\)\.tar/\1/' | sort -u)
  if [ -f "data/DoTA/.${C}_ready" ]; then echo "$C already on local SSD"
  elif [ -n "$n" ] && [ "$(ls "$DRIVE/data/$C".*of"$n".tar | wc -l)" = "$n" ]; then
    mkdir -p data/DoTA && t0=$(date +%s)
    ls "$DRIVE/data/$C".*of"$n".tar | xargs -P "$n" -I{} tar -xf {} -C data/DoTA
    python tools/check_cache.py "data/DoTA/$C"
    touch "data/DoTA/.${C}_ready"; echo "$C restored in $(( $(date +%s) - t0 ))s"
  else echo "$C is not complete on Drive: run colab/setup_cache256.sh first"; exit 1; fi
elif [ -f data/DoTA/.cache_ready ]; then
  echo "cache already on local SSD"
elif [ -f "$DRIVE/data/cache_128.tar" ]; then
  echo "restoring cache from Drive ($(du -h "$DRIVE/data/cache_128.tar" | cut -f1)) ..."
  mkdir -p data/DoTA && t0=$(date +%s)
  tar -xf "$DRIVE/data/cache_128.tar" -C data/DoTA
  touch data/DoTA/.cache_ready
  echo "restored in $(( $(date +%s) - t0 ))s"
else
  echo "NO CACHE YET. First time only, run inside tmux (~1-1.5 h):"
  echo "   tmux new -s data 'bash colab/setup_data.sh 2>&1 | tee data_setup.log'"
fi

mkdir -p "$DRIVE/outputs"
echo "-- disk"; df -h /content | tail -1
echo "bootstrap done"
