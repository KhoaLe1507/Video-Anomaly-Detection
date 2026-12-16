#!/usr/bin/env bash
# Runs ON the Colab VM. Trains the movad_scratch runs one after another, then releases the VM.
#   MAX_HOURS=5.5 bash colab/movad_queue.sh start
# Jobs are the lines of /content/queue.txt (arguments after "NAME=... INIT=..." go to movad_scratch/run.sh); the next
# line is read only when a job ends, so the file can be edited while training runs. Outputs and logs go to Drive.
# At MAX_HOURS the current job is stopped; it resumes from its last epoch when the same line is run again on a new VM.
set -uo pipefail
cd "$(dirname "$0")/.."
export OUT_ROOT=/content/drive/MyDrive/VAD/outputs/movad_scratch
Q=/content/queue.txt; LOG=$OUT_ROOT/queue.log

if [ "${1:-}" = start ]; then
  [ -f data/DoTA/.cache_ready ] && [ -d /content/drive/MyDrive ] || { echo "cache or Drive missing"; exit 1; }
  tmux has-session -t movad 2>/dev/null && { echo "already running"; exit 1; }
  mkdir -p "$OUT_ROOT"
  [ -f $Q ] || printf '%s\n' "1_hybrid" "2_lstm" "1_conv" "2_no_lstm" \
    "NAME=2_lstm_conv INIT=1_conv 2_lstm model.stages=[conv,conv,conv,conv]" > $Q
  tmux new-session -d -s movad "MAX_HOURS=${MAX_HOURS:?set MAX_HOURS} bash colab/movad_queue.sh work 2>&1 | tee -a $LOG; python colab/stop_self.py 2>&1 | tee -a $LOG"
  echo "started: tmux session movad, log $LOG"; exit 0
fi

end=$(( $(date +%s) + $(python -c "print(int(${MAX_HOURS}*3600))") ))
say() { echo "[queue $(date -u +%H:%M:%S)] $*"; }
say "commit $(git rev-parse --short HEAD), stop after ${MAX_HOURS} h"
python -m movad_scratch.train --config movad_scratch/configs/1_hybrid.yaml --bench
while [ -s $Q ]; do
  left=$(( end - $(date +%s) )); [ $left -gt 300 ] || { say "time limit"; break; }
  job=$(head -n 1 $Q); sed -i 1d $Q
  [ -n "$job" ] || continue
  read -ra words <<< "$job"; vars=()
  while [[ ${words[0]} =~ ^(NAME|INIT)= ]]; do vars+=("${words[0]}"); words=("${words[@]:1}"); done
  say "START $job"
  timeout -k 60 $left env "${vars[@]}" bash movad_scratch/run.sh "${words[@]}"; rc=$?
  say "END rc=$rc $job"
  [ $rc -eq 124 ] && { say "time limit"; break; }
  if [ $rc -ne 0 ]; then                                  # up to 10 minutes to repair: edit the queue, then touch /content/go
    say "FAILED, waiting for /content/go"; rm -f /content/go
    for _ in $(seq 60); do [ -f /content/go ] && break; sleep 10; done
  fi
done
say "QUEUE DONE"
