#!/usr/bin/env bash
# Runs ON the Colab VM: starts colab/timevad_pipeline.sh in tmux session "tv" (survives SSH drops).
#   bash colab/timevad_start.sh [all|quick|full]
# Console log: /content/drive/MyDrive/VAD/outputs/timevad_pipeline_console.log
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
MODE=${1:-all}
LOG=/content/drive/MyDrive/VAD/outputs/timevad_pipeline_console.log
command -v tmux >/dev/null || { apt-get -qq update && apt-get -qq install -y tmux >/dev/null; }
tmux has-session -t tv 2>/dev/null && { echo "tmux session 'tv' already running"; exit 1; }
tmux new-session -d -s tv "cd $REPO && bash colab/timevad_pipeline.sh $MODE 2>&1 | tee -a $LOG"
echo "started: tmux session 'tv', mode $MODE, log $LOG"
