#!/usr/bin/env bash
# TIME-VAD-scratch, whole pipeline on ONE Colab A100 VM. Runs ON the VM, inside tmux (see timevad_start.sh).
#   bash colab/timevad_pipeline.sh [quick|full|all]      (default: all = quick check, then full)
# Every stage is resumable: re-running skips finished stages and resumes interrupted training.
# Outputs on Drive: VAD/outputs/time_vad_scratch[_quick]/ ; features on local SSD /content/feats (re-extracted if lost).
# On success the VM is released (colab/stop_self.py). On failure it stays up FAIL_GRACE s (default 1800) for debugging,
# then is released anyway.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
MODE=${1:-all}
SPL=outputs/time_vad_scratch/splits                       # in git: train/val/test + fold lists
ENC_CFG=configs/timevad_scratch_encoder.yaml

stage() { echo; echo "=================== [$(date '+%F %T')] $*"; }
fail() { echo "[pipeline] FAILED: $*"; echo "[pipeline] VM kept for ${FAIL_GRACE:-1800}s for debugging"; sleep "${FAIL_GRACE:-1800}"; python colab/stop_self.py; exit 1; }
timing() { echo "$(date '+%F %T'),$1,$2,$3" >> "$D/pipeline_timing.csv"; }

run_mode() {
  local Q=$1
  if [ "$Q" = quick ]; then
    D=/content/drive/MyDrive/VAD/outputs/time_vad_scratch_quick; F=/content/feats_quick
    ENC_SET=(train.epochs=1 train.warmup_epochs=0 data.samples_per_epoch=6400); HEAD_IT=(--iters 300 --eval-every 100); FIN=(--limit 25)
    ENCODERS=(full); HEAD_GROUPS=(A); PRESETS=(code)
  else
    D=/content/drive/MyDrive/VAD/outputs/time_vad_scratch; F=/content/feats
    ENC_SET=(); HEAD_IT=(--eval-every 500); FIN=()
    ENCODERS=(full fold0 fold1); HEAD_GROUPS=(A B0 B1); PRESETS=(code paper)
  fi
  mkdir -p "$D" "$F"; cp -r "$SPL" "$D/" 2>/dev/null || true
  L_TRAIN=$SPL/train_videos.txt; L_VAL=$SPL/val_videos.txt; L_TEST=$SPL/test_videos.txt
  if [ "$Q" = quick ]; then    # small explicit subsets; test = first 25 videos in TIME-VAD's DOTA_val.list order
    mkdir -p "$F/lists"; head -n 80 $SPL/train_videos.txt > "$F/lists/train.txt"; head -n 20 $SPL/val_videos.txt > "$F/lists/val.txt"
    head -n 25 third_party/TIME-VAD/data/DOTA/DOTA_val.list | sed 's#.*/##; s#\.npy$##' > "$F/lists/test.txt"
    L_TRAIN=$F/lists/train.txt; L_VAL=$F/lists/val.txt; L_TEST=$F/lists/test.txt
  fi
  [ -f "$D/pipeline_timing.csv" ] || echo "time,stage,event,seconds" > "$D/pipeline_timing.csv"

  # ---------------- 1. encoders (from scratch)
  for E in "${ENCODERS[@]}"; do
    OUT=$D/encoder_$E
    [ -f "$OUT/reports/final_metrics_best.json" ] && { echo "[pipeline] encoder_$E done"; continue; }
    stage "encoder_$E ($Q)"; t0=$(date +%s)
    SET=(output_dir=$OUT "${ENC_SET[@]}")
    [ "$E" != full ] && SET+=(data.train_subset=$SPL/${E}_videos.txt)
    FLAG=(); [ -f "$OUT/checkpoints/last.pth" ] && FLAG=(--resume)
    [ "$Q" = quick ] && FLAG=(--overwrite)
    python -m src.train --config $ENC_CFG --set "${SET[@]}" "${FLAG[@]}" 2>&1 | tee -a "$OUT.console.log"
    [ "${PIPESTATUS[0]}" = 0 ] && [ -f "$OUT/reports/final_metrics_best.json" ] || fail "encoder_$E"
    timing "encoder_$E" done $(( $(date +%s) - t0 ))
  done

  # ---------------- 2. 10-crop features (local SSD)
  for E in "${ENCODERS[@]}"; do
    [ -f "$F/$E/.done" ] && { echo "[pipeline] features $E done"; continue; }
    stage "extract $E ($Q)"; t0=$(date +%s)
    case $E in full) V=$L_TRAIN;; fold0) V=$SPL/fold1_videos.txt;; fold1) V=$SPL/fold0_videos.txt;; esac
    for L in $V $L_VAL $L_TEST; do
      python -m src.timevad.extract --ckpt "$D/encoder_$E/checkpoints/best.pth" --videos "$L" --out "$F/$E" \
        2>&1 | tee -a "$D/extract_$E.log"; [ "${PIPESTATUS[0]}" = 0 ] || fail "extract $E $L"
    done
    touch "$F/$E/.done"; timing "extract_$E" done $(( $(date +%s) - t0 ))
  done

  # ---------------- 3. TIME-VAD heads (official model + losses); the presets of one feature set run in parallel
  for G in "${HEAD_GROUPS[@]}"; do
    case $G in A) FE=full; TR=$L_TRAIN;; B0) FE=fold0; TR=$SPL/fold1_videos.txt;; B1) FE=fold1; TR=$SPL/fold0_videos.txt;; esac
    pids=(); names=(); t0=$(date +%s)
    for P in "${PRESETS[@]}"; do
      H=${G}_$P; OUT=$D/heads/$H
      [ -f "$OUT/DONE" ] && { echo "[pipeline] head $H done"; continue; }
      stage "head $H ($Q)"; mkdir -p "$OUT"
      python -m src.timevad.train_head --feat-dir "$F/$FE" --train-videos "$TR" --val-videos $L_VAL \
        --out "$OUT" --preset "$P" "${HEAD_IT[@]}" >> "$OUT/console.log" 2>&1 &
      pids+=($!); names+=($H)
    done
    for i in "${!pids[@]}"; do wait "${pids[$i]}"; done
    for H in "${names[@]}"; do tail -n 3 "$D/heads/$H/console.log"; [ -f "$D/heads/$H/DONE" ] || fail "head $H"; done
    [ ${#names[@]} -gt 0 ] && timing "heads_$G" done $(( $(date +%s) - t0 ))
  done

  # ---------------- 4. selection on val -> test once -> reports
  if [ ! -f "$D/final/reports/DONE" ]; then
    stage "final evaluation ($Q)"; t0=$(date +%s)
    python - "$D" "$F" "$Q" <<'EOF'
import json, sys
D, F, Q = sys.argv[1:]
spec = {"A_code": [[f"{D}/heads/A_code", f"{F}/full"]]}
enc = {"full": [f"{F}/full"]}
if Q == "full":
    spec["A_paper"] = [[f"{D}/heads/A_paper", f"{F}/full"]]
    for p in ("code", "paper"):
        spec[f"B_{p}"] = [[f"{D}/heads/B0_{p}", f"{F}/fold0"], [f"{D}/heads/B1_{p}", f"{F}/fold1"]]
    enc["crossfit_folds"] = [f"{F}/fold0", f"{F}/fold1"]
json.dump(spec, open(f"{D}/final_spec.json", "w"), indent=1); json.dump(enc, open(f"{D}/final_encoder_spec.json", "w"), indent=1)
EOF
    python -m src.timevad.final_eval --spec "$D/final_spec.json" --encoder-spec "$D/final_encoder_spec.json" \
      --val-videos $L_VAL --out "$D/final" "${FIN[@]}" 2>&1 | tee -a "$D/final.console.log"
    [ "${PIPESTATUS[0]}" = 0 ] && [ -f "$D/final/reports/DONE" ] || fail "final evaluation"
    timing final done $(( $(date +%s) - t0 ))
  fi
  stage "mode $Q finished"
}

bash tools/fetch_timevad.sh || fail "fetch official TIME-VAD code"
[ -f data/DoTA/.cache_ready ] || fail "no frame cache (run colab/bootstrap.sh)"
[ -d /content/drive/MyDrive ] || fail "Drive not mounted"
python -c "import sklearn, pandas" || fail "python deps"
case $MODE in
  quick) run_mode quick ;;
  full) run_mode full ;;
  all) run_mode quick; run_mode full ;;
  *) echo "usage: $0 quick|full|all"; exit 2 ;;
esac
stage "PIPELINE COMPLETE"
if [ "${AUTO_STOP:-1}" = 1 ]; then python colab/stop_self.py; fi
