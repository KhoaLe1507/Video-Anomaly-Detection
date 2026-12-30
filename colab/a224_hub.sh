#!/usr/bin/env bash
# Runs ON a rented GPU VM without Google Drive. RUN_NAME=dota_cap_224 (default): CONTINUES run A at 224 px from its checkpoint on Hugging Face.
# RUN_NAME=dota_cap_a3: run A3 (oneshot/pyramid.py), new or continued; the data must have been pushed (colab/a224_hf.py push).
# Ends after 50 epochs (stop_epoch of the config). Validation only. Every epoch is saved on Hugging Face. Log: /content/$LOG.log
# Needs /content/.hf_token, HF_DATA, HF_RUN. Releases the VM 10 min after the end, also after an error.
set -euo pipefail
cd "$(dirname "$0")/.."; R=$PWD; export VAD=/content/vad RUN_NAME=${RUN_NAME:-dota_cap_224}; LOOP=
exec > >(tee -a /content/${LOG:-a224}.log) 2>&1
finish() {
  rc=$?; trap - EXIT; set +e
  if [ -n "$LOOP" ]; then kill $LOOP 2>/dev/null; for i in 1 2 3; do python colab/a224_hf.py push-run $VAD && break; sleep 30; done; fi
  echo "A224 HUB rc=$rc"
  (cd /content && rmdir -p drive/MyDrive/VAD/outputs 2>/dev/null)          # an empty folder made by bootstrap.sh; stop_self.py would take it for Drive
  nohup bash -c "sleep ${LINGER:-600}; python $R/colab/stop_self.py" >/content/stop_self.log 2>&1 </dev/null &
  exit $rc
}
trap finish EXIT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /content | tail -1
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge 39000 ] || { echo "a GPU with 40 GB is needed"; exit 1; }
pip install -q -U huggingface_hub
python colab/a224_hf.py pull-run $VAD                                      # cheap, and stops here if there is nothing to continue
mkdir -p $VAD/outputs/oneshot/$RUN_NAME; python tools/pick_checkpoint.py $VAD/outputs/oneshot/$RUN_NAME
SKIP_DOTA_CACHE=1 bash colab/bootstrap.sh
[ -f data/DoTA/.cache_256_ready ] || python colab/a224_hf.py pull-data $VAD
python colab/a224_hf.py loop $VAD & LOOP=$!
MAX_HOURS=${MAX_HOURS:-20} bash colab/$([ $RUN_NAME = dota_cap_a3 ] && echo oneshot224_a3 || echo oneshot224_a).sh
