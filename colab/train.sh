#!/usr/bin/env bash
# Runs ON the Colab VM. Starts training detached in tmux (survives SSH drops), outputs on Drive.
#   bash colab/train.sh quick        # ~10 min end-to-end test: 2 short epochs + val + final test eval
#   bash colab/train.sh full         # full recipe; automatically --resume if a checkpoint exists
#   bash colab/train.sh full --set train.epochs=10        # extra overrides are passed through
# Watch:  tmux attach -t train      (detach: Ctrl-b d)      Log: <output_dir>/train_console.log
# The VM is RELEASED when training ends (stops billing, even if your PC is off). Keep it: AUTO_STOP=0 bash colab/train.sh ...
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
MODE=${1:-quick}; shift || true
CFG=configs/r2plus1d_colab_a100.yaml
OUT_ROOT=/content/drive/MyDrive/VAD/outputs

[ -f data/DoTA/.cache_ready ] || { echo "No frame cache: run 'bash colab/bootstrap.sh' (or setup_data.sh the first time)"; exit 1; }
[ -d /content/drive/MyDrive ] || { echo "Drive not mounted: run 'colab drivemount -s vad' from WSL"; exit 1; }
tmux has-session -t train 2>/dev/null && { echo "tmux session 'train' already running: tmux attach -t train"; exit 1; }

case "$MODE" in
  quick)
    OUT=$OUT_ROOT/quicktest_$(date +%Y%m%d_%H%M)
    ARGS=(--set "output_dir=$OUT" train.epochs=2 train.warmup_epochs=1 data.samples_per_epoch=12800 --overwrite) ;;
  full)
    OUT=$OUT_ROOT/r2plus1d_colab_a100
    ARGS=()
    [ -f "$OUT/checkpoints/last.pth" ] && ARGS+=(--resume) ;;
  *) echo "usage: $0 quick|full [--set k=v ...]"; exit 1 ;;
esac

mkdir -p "$OUT"
CMD="python -m src.train --config $CFG ${ARGS[*]} $* 2>&1 | tee -a $OUT/train_console.log"
echo "output: $OUT"; echo "cmd:    $CMD"
if [ "${AUTO_STOP:-1}" = 1 ]; then TAIL="python colab/stop_self.py"; echo "auto-stop: ON (VM released when training ends)"
else TAIL="sleep infinity"; echo "auto-stop: OFF -- remember: colab stop -s vad"; fi
tmux new-session -d -s train "cd $REPO && $CMD; echo; echo '[train.sh] finished (exit '\$?')'; $TAIL"
echo "started in tmux session 'train'  ->  tmux attach -t train"
