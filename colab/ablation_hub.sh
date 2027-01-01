#!/usr/bin/env bash
# Runs ON a rented GPU VM without Google Drive: an ABLATION of run A (112 px, random init), a new run or continued if Hugging Face holds a checkpoint.
# As control_hub.sh. Before training, the config must differ from run A only in the losses (and the place pooling). Validation only. The measured speed must fit in MAX_CU at
# CU_PER_HOUR. Every epoch is saved on Hugging Face. Log: /content/ablation.log. Releases the VM 10 min after the end.
set -euo pipefail
cd "$(dirname "$0")/.."; R=$PWD; export VAD=/content/vad RUN_NAME=ablation_${ABLATION:-frame_only}; C=oneshot/configs/$RUN_NAME.yaml; LOOP=; O=$VAD/outputs/oneshot/$RUN_NAME
exec > >(tee -a /content/${LOG:-ablation}.log) 2>&1
finish() {
  rc=$?; trap - EXIT; set +e
  if [ -n "$LOOP" ]; then kill $LOOP 2>/dev/null; for i in 1 2 3; do python colab/a224_hf.py push-run $VAD && break; sleep 30; done; fi
  echo "ABLATION HUB rc=$rc"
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
W=$(( $(nproc) > 4 ? $(nproc) - 2 : 2 )); run() { python -m oneshot.train --config $C "$@"; }
echo "== check: only the losses differ from run A"
python - $C <<'P'
import sys
from movad_scratch.train import load_config
a, b = load_config("oneshot/configs/dota_cap.yaml"), load_config(sys.argv[1]); flat = lambda c: {f"{k}.{j}": v for k, d in c.items() if isinstance(d, dict) for j, v in d.items()}
a, b = flat(a), flat(b); d = {k: (a.get(k), b.get(k)) for k in {*a, *b} if a.get(k) != b.get(k)}; print(d)
bad = [k for k in d if not k.startswith("loss.") and k not in ("model.grad_checkpoint", "train.stop_epoch", "train.patience", "model.place_pool")]; sys.exit(f"also changed: {bad}" if bad or b.get("control_init") else 0)
P
echo "== speed"
CK=false; run --bench --set data.num_workers=$W | tee bench.log || { CK=true; echo "does not fit: gradient checkpointing on, as run A"; run --bench --set data.num_workers=$W model.grad_checkpoint=true | tee bench.log; }
python - $O ${MAX_CU:-34} ${CU_PER_HOUR:-2.7} <<'P'
import json, os, sys, torch
b = open("bench.log").read(); b = json.loads(b[b.index("{"):b.rindex("}") + 1]); p = sys.argv[1] + "/checkpoints/last.pth"; left = 40 - (torch.load(p, map_location="cpu", weights_only=False)["epoch"] if os.path.exists(p) else 0)
c = float(sys.argv[3]); h = left * (b["min_per_epoch_train"] + 3.5) / 60; print(f"{left} epochs, {b['windows_per_s']} windows/s, about {h:.1f} h = {c * h:.0f} CU at {c} per hour, limit {sys.argv[2]}"); sys.exit(c * h > float(sys.argv[2]))
P
python colab/a224_hf.py loop $VAD & LOOP=$!
echo "== training"
for i in 1 2 3; do
  python tools/pick_checkpoint.py $O
  rc=0; timeout $(( ${MAX_HOURS:-18} * 3600 )) python -m oneshot.train --config $C --resume --set data.num_workers=$W model.grad_checkpoint=$CK output_dir=$O || rc=$?
  [ $rc = 0 ] && { echo "== TRAINING FINISHED"; break; }
  [ $rc = 124 ] && { echo "== TIME LIMIT"; break; }
  echo "crashed (rc $rc), try $i"; sleep 20
done
[ $rc = 0 ] || [ $rc = 124 ]
