#!/usr/bin/env bash
# Runs ON a Colab GPU VM (an L4 is enough), as a cell of the Colab page:   bash colab/score_simpletad.sh [model ...]     default: dapt-s
# Released Simple-TAD models on DoTA test (tools/score_simpletad.py). Original frames: Drive VAD/data/raw/dota-dataset.zip, copied to the VM disk.
# Results and unfinished work on Drive VAD/outputs/simple_tad: run again to continue.
set -euo pipefail
cd "$(dirname "$0")/.."
D=/content/drive/MyDrive/VAD; Z=$D/data/raw/dota-dataset.zip; L=data/DoTA/raw/dota-dataset.zip; O=$D/outputs/simple_tad
nvidia-smi -L || { echo "no GPU"; exit 1; }
[ -f "$Z" ] && [ -f "$Z.done" ] || { echo "$Z is missing or incomplete"; exit 1; }
SKIP_DOTA_CACHE=1 bash colab/bootstrap.sh
[ -d third_party/ext_simple-tad/simple-tad ] || git clone -q https://github.com/tue-mps/simple-tad third_party/ext_simple-tad/simple-tad
git -C third_party/ext_simple-tad/simple-tad checkout -q dce2c50         # the version our scoring was compared with
n=$(stat -c %s "$Z"); mkdir -p data/DoTA/raw "$O"
if [ "$(stat -c %s $L 2>/dev/null || echo 0)" != "$n" ]; then
  [ "$(df --output=avail --block-size=1 /content | tail -1)" -gt $(( n + 5000000000 )) ] || { echo "not enough VM disk"; exit 1; }
  t=$(date +%s); cp "$Z" $L; echo "zip copied: $n bytes in $(( $(date +%s) - t )) s"
fi
[ "$(stat -c %s $L)" = "$n" ] || { echo "copy incomplete"; exit 1; }
for m in "${@:-dapt-s}"; do
  python tools/score_simpletad.py score --model "$m" --frames $L --out "$O" --workers "$(nproc)" 2>&1 | tee -a "$O/$m.log"
done
echo "SIMPLETAD OK"
