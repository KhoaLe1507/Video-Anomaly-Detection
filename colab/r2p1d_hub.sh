#!/usr/bin/env bash
# Runs ON a rented GPU VM without Google Drive: CONTINUES R(2+1)D at 112 px (r2p1d_cap) from Hugging Face up to stop_epoch of r2p1d_cap_hub.yaml.
# The run began on the 128 px caches; here they are made from the 256 px ones. Before training, best.pth must give its own val AUC again, and the
# measured speed must fit in MAX_CU at CU_PER_HOUR (A100 10, L4 2.7). Validation only. Every epoch is saved on Hugging Face. Log: /content/$LOG.log. Releases the VM 10 min after the end.
set -euo pipefail
cd "$(dirname "$0")/.."; R=$PWD; export VAD=/content/vad RUN_NAME=r2p1d_cap; LOOP=; O=$VAD/outputs/oneshot/$RUN_NAME
exec > >(tee -a /content/${LOG:-r2p1d}.log) 2>&1
finish() {
  rc=$?; trap - EXIT; set +e
  if [ -n "$LOOP" ]; then kill $LOOP 2>/dev/null; for i in 1 2 3; do python colab/a224_hf.py push-run $VAD && break; sleep 30; done; fi
  echo "R2P1D HUB rc=$rc"
  (cd /content && rmdir -p drive/MyDrive/VAD/outputs 2>/dev/null)
  nohup bash -c "sleep ${LINGER:-600}; python $R/colab/stop_self.py" >/content/stop_self.log 2>&1 </dev/null &
  exit $rc
}
trap finish EXIT
echo "== $(date -u) commit $(git rev-parse --short HEAD)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q -U huggingface_hub
python colab/a224_hf.py pull-run $VAD; mkdir -p $O/reports $O/predictions $O/logs; python tools/pick_checkpoint.py $O
SKIP_DOTA_CACHE=1 bash colab/bootstrap.sh
[ -f data/DoTA/.cache_256_ready ] || python colab/a224_hf.py pull-data $VAD
python tools/data_manifest.py restore-cap
[ -d data/CAP/frames_256 ] || for t in $VAD/data/cap_256.*.tar; do tar -xf "$t" -C data/CAP; done
python tools/shrink_cache.py data/DoTA/cache_256 data/DoTA/cache_128; python tools/shrink_cache.py data/CAP/frames_256 data/CAP/frames_128; df -h /content | tail -1
W=$(( $(nproc) > 4 ? $(nproc) - 2 : 2 )); run() { python -m oneshot.train --config oneshot/configs/r2p1d_cap_hub.yaml "$@"; }
echo "== check: val AUC of best.pth on these images"
run --eval val --set output_dir=$O data.num_workers=$W >/dev/null
python - $O <<'P'
import csv, json, sys
m = json.load(open(sys.argv[1] + "/reports/val_metrics.json")); r = {int(x["epoch"]): x for x in csv.DictReader(open(sys.argv[1] + "/logs/epoch_metrics.csv"))}[m["epoch"]]
d = {k: 100 * (m[k] - float(r["val_" + k])) for k in ("auc_movad", "pm_auc", "auc_t15")}
print(f"epoch {m['epoch']}: now", {k: round(100 * m[k], 2) for k in d}, "minus the first run", {k: round(v, 2) for k, v in d.items()}); sys.exit(any(abs(v) > 0.2 for v in d.values()))
P
echo "== speed"
run --bench --set data.num_workers=$W | tee bench.log
python - $O ${MAX_CU:-70} ${CU_PER_HOUR:-10} <<'P'
import json, sys, torch, yaml
b = open("bench.log").read(); b = json.loads(b[b.index("{"):b.rindex("}") + 1]); left = 38 - torch.load(sys.argv[1] + "/checkpoints/last.pth", map_location="cpu", weights_only=False)["epoch"]
c = float(sys.argv[3]); h = left * (b["min_per_epoch_train"] + 2.5) / 60; print(f"{left} epochs, {b['windows_per_s']} windows/s, about {h:.1f} h = {c * h:.0f} CU at {c} per hour, limit {sys.argv[2]}"); sys.exit(c * h > float(sys.argv[2]))
P
python colab/a224_hf.py loop $VAD & LOOP=$!
echo "== training"
for i in 1 2 3; do
  python tools/pick_checkpoint.py $O
  rc=0; timeout $(( ${MAX_HOURS:-16} * 3600 )) python -m oneshot.train --config oneshot/configs/r2p1d_cap_hub.yaml --resume --set data.num_workers=$W output_dir=$O || rc=$?
  [ $rc = 0 ] && { echo "== TRAINING FINISHED"; break; }
  [ $rc = 124 ] && { echo "== TIME LIMIT"; break; }
  echo "crashed (rc $rc), try $i"; sleep 20
done
[ $rc = 0 ] || [ $rc = 124 ]
