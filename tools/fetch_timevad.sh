#!/usr/bin/env bash
# Fetches the official TIME-VAD code at the pinned commit into third_party/TIME-VAD (not committed to this repo:
# the authors' license allows research/academic use only). Idempotent; verifies the commit.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); DST=$REPO/third_party/TIME-VAD
COMMIT=4300de98055c80fc646b334d5123dbb56a174fb4
if [ -d "$DST/.git" ] && [ "$(git -C "$DST" rev-parse HEAD)" = "$COMMIT" ]; then echo "TIME-VAD @ ${COMMIT:0:7} present"; exit 0; fi
rm -rf "$DST"; git clone -q https://github.com/sumitmishra209/TIME-VAD "$DST"
git -C "$DST" checkout -q "$COMMIT"
rm -f "$DST/data/clip_features1.npy" "$DST/data/clip_features2.npy"   # CLIP text-encoder outputs: deliberately unused
echo "TIME-VAD @ ${COMMIT:0:7} fetched (CLIP anchor features removed)"
