#!/usr/bin/env bash
# Start (or reuse) a Colab session and prepare it. Run from WSL (Colab CLI is Linux/macOS only):
#   bash colab/up.sh                          # A100 session "vad" (9.6 CU/h): for training only
#   GPU=CPU HIGHMEM=1 bash colab/up.sh        # 8-vCPU CPU VM (0.26 CU/h): for data preparation
# Then connect:  ssh colab   (or VS Code > Remote-SSH > colab)
# A session bills per hour while it EXISTS, busy or idle: train.sh / setup_data.sh release it when done,
# otherwise run  colab stop -s vad
set -euo pipefail
SESSION=${SESSION:-vad}
GPU=${GPU:-A100}
HIGHMEM=${HIGHMEM:-0}
BRANCH=${BRANCH:-colab-setup}
REPO_URL=${REPO_URL:-https://github.com/KhoaLe1507/Video-Anomaly-Detection.git}
REMOTE_REPO=/content/Video-Anomaly-Detection
export PATH="$HOME/.local/bin:$PATH"

# one SSH connection per VM: a closing one gives HTTP 429 (exit 255), so retry; other exit codes are returned as they are
rsh() { local rc i; for i in 1 2 3 4 5 6; do rc=0; colab ssh --force -s "$SESSION" -- "$1" </dev/null || rc=$?; [ $rc = 255 ] || return $rc; sleep 5; done; return 255; }

DRIVE_WAIT=${DRIVE_WAIT:-600}   # seconds to wait for the Drive consent click
CREATED=0
# A session we created is released again if this script fails or is interrupted (no idle billing)
cleanup() { rc=$?; if [ $rc -ne 0 ] && [ "$CREATED" = 1 ]; then
  echo "up.sh failed (rc=$rc): stopping session '$SESSION' so it does not bill idle"; colab stop -s "$SESSION" || true; fi; }
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

echo "== 1/5 session '$SESSION' ($GPU)"
if colab status -s "$SESSION" >/dev/null 2>&1; then
  echo "reusing existing session"
else
  CREATED=1
  extra=(); [ "$HIGHMEM" = 1 ] && extra=(--high-mem)
  [ "$GPU" != CPU ] && extra+=(--gpu "$GPU")
  for i in 1 2 3 4 5; do colab new -s "$SESSION" "${extra[@]}" && break; echo "allocation failed, retry $i/5 in 60s"; sleep 60; done
fi
rsh "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'CPU runtime'; echo \"vCPU \$(nproc)\"; df -h /content | tail -1"

echo "== 2/5 Google Drive"
if rsh "test -d /content/drive/MyDrive"; then
  echo "already mounted"
else
  # opens a consent URL: approve with the SAME Google account, then press Enter here
  echo "(no approval within ${DRIVE_WAIT}s => a session created by this run is stopped)"
  timeout "$DRIVE_WAIT" colab drivemount -s "$SESSION" || true
  rsh "test -d /content/drive/MyDrive" || { echo "Drive NOT mounted"; exit 1; }
fi

echo "== 3/5 Kaggle credentials"
for f in "$HOME/.kaggle/kaggle.json" "/mnt/c/Users/${WIN_USER:-Windows}/.kaggle/kaggle.json" \
         "$HOME/.kaggle/access_token" "/mnt/c/Users/${WIN_USER:-Windows}/.kaggle/access_token"; do
  if [ -f "$f" ]; then
    name=$(basename "$f")
    colab upload -s "$SESSION" "$f" "/content/$name" >/dev/null
    rsh "mkdir -p /root/.kaggle && mv -f /content/$name /root/.kaggle/$name && chmod 600 /root/.kaggle/$name"
    echo "uploaded $name"; break
  fi
done
rsh "ls /root/.kaggle 2>/dev/null || echo 'no local Kaggle token: setup_data.sh will look in Drive VAD/secrets/'"

echo "== 4/5 code ($BRANCH)"
rsh "if [ -d $REMOTE_REPO/.git ]; then cd $REMOTE_REPO && git fetch -q origin && git checkout -q $BRANCH && git pull -q --ff-only; \
     else git clone -q -b $BRANCH $REPO_URL $REMOTE_REPO; fi && cd $REMOTE_REPO && git log --oneline -1"

echo "== 5/5 bootstrap"
rsh "SKIP_DOTA_CACHE=${SKIP_DOTA_CACHE:-0} CACHE_SIZE=${CACHE_SIZE:-128} bash $REMOTE_REPO/colab/bootstrap.sh"

echo
echo "Ready. Connect with:  ssh colab    (VS Code: Remote-SSH -> colab, open $REMOTE_REPO)"
echo "Stop billing when done:  colab stop -s $SESSION"
