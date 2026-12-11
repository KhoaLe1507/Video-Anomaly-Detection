#!/usr/bin/env bash
# Start (or reuse) the Colab GPU session and prepare it. Run from WSL (Colab CLI is Linux/macOS only):
#   bash colab/up.sh                  # A100 session "vad", branch from $BRANCH
#   GPU=L4 SESSION=test bash colab/up.sh
# Then connect:  ssh colab   (or VS Code > Remote-SSH > colab)
set -euo pipefail
SESSION=${SESSION:-vad}
GPU=${GPU:-A100}
HIGHMEM=${HIGHMEM:-0}
BRANCH=${BRANCH:-colab-setup}
REPO_URL=${REPO_URL:-https://github.com/KhoaLe1507/Video-Anomaly-Detection.git}
REMOTE_REPO=/content/Video-Anomaly-Detection
export PATH="$HOME/.local/bin:$PATH"

rsh() { colab ssh -s "$SESSION" -- "$1"; }

echo "== 1/5 session '$SESSION' ($GPU)"
if colab status -s "$SESSION" >/dev/null 2>&1; then
  echo "reusing existing session"
else
  extra=(); [ "$HIGHMEM" = 1 ] && extra=(--high-mem)
  colab new -s "$SESSION" --gpu "$GPU" "${extra[@]}"
fi
rsh "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /content | tail -1"

echo "== 2/5 Google Drive"
if rsh "test -d /content/drive/MyDrive"; then
  echo "already mounted"
else
  colab drivemount -s "$SESSION"     # opens a consent URL: approve with the SAME Google account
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
rsh "bash $REMOTE_REPO/colab/bootstrap.sh"

echo
echo "Ready. Connect with:  ssh colab    (VS Code: Remote-SSH -> colab, open $REMOTE_REPO)"
echo "Stop billing when done:  colab stop -s $SESSION"
