#!/usr/bin/env bash
# Runs ON a Colab GPU VM (T4 or L4) with Drive mounted, as a cell:   bash colab/test224.sh <config name> <best.pth on Drive>
# Final scores of one finished 224 px model: DoTA test, then DADA-2000 test (zero-shot). Once per model; never used to choose a design.
# Reads Drive VAD/data/cache_256.*of4.tar and dada_256.tar; only the test videos are unpacked. Results: Drive VAD/outputs/test224/<config name>. Run again to continue.
set -euo pipefail
cd "$(dirname "$0")/.."; N=${1:?config name}; CK=${2:?checkpoint}
D=/content/drive/MyDrive/VAD; O=$D/outputs/test224/$N; mkdir -p "$O"/{checkpoints,predictions,reports}
exec > >(tee -a "$O/console.log") 2>&1
echo "== $(date -u) commit $(git rev-parse --short HEAD)"; nvidia-smi -L || { echo "no GPU"; exit 1; }
[ -f "$CK" ] || { echo "$CK is missing"; exit 1; }
for f in $D/data/cache_256.{0,1,2,3}of4.tar $D/data/dada_256.tar; do [ -f "$f" ] || { echo "$f is missing"; exit 1; }; done
cmp -s "$CK" "$O/checkpoints/best.pth" || cp "$CK" "$O/checkpoints/best.pth"
SKIP_DOTA_CACHE=1 bash colab/bootstrap.sh
python - "$O" "$N" <<'P'
import sys, torch, yaml
from movad_scratch.train import load_config
c = torch.load(sys.argv[1] + "/checkpoints/best.pth", map_location="cpu", weights_only=False); m = load_config(f"oneshot/configs/{sys.argv[2]}.yaml")["model"]
assert c["origin"] == "oneshot" and {k: c["config"]["model"].get(k) for k in m} == m, "this checkpoint belongs to another config"
print("checkpoint of epoch", c["epoch"] - 1)
P
W=$(( $(nproc) > 4 ? 4 : 2 ))
if [ ! -f "$O/reports/test_metrics.json" ]; then
  if [ ! -f data/DoTA/.test_256_ready ]; then
    for k in 0 1 2 3; do echo $k; done | xargs -P 2 -I{} python tools/untar_test.py $D/data/cache_256.{}of4.tar data/DoTA outputs/time_vad_scratch/splits/test_videos.txt
    python tools/untar_test.py --check data/DoTA/cache_256 outputs/time_vad_scratch/splits/test_videos.txt; touch data/DoTA/.test_256_ready
  fi
  echo "== DoTA test"; python -m oneshot.train --config "oneshot/configs/$N.yaml" --eval test --set output_dir="$O" data.num_workers=$W
fi
if [ ! -f "$O/dada/metrics_test.json" ]; then
  [ -f data/DADA2000/.test_256_ready ] || { mkdir -p data/DADA2000; tar -xf $D/data/dada_256.tar -C data/DADA2000; touch data/DADA2000/.test_256_ready; }
  echo "== DADA test"; python -m oneshot.eval_dada --run "$O"
fi
echo "TEST224 OK"
