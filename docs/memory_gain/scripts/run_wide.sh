#!/bin/bash
# Wide-feature probe: PCA 256 per layer (vs 64), GRU dim 256 (vs 128); frame / L16 / L64.
cd "$(dirname "$0")/../../.." || exit 1
A=docs/memory_gain/scripts
W=outputs/external/whr_wide; mkdir -p $W/runs
[ -f $W/prep/val.npz ] || python $A/wide_prepare.py outputs/external/whr 256 $W > $W/prepare.log 2>&1 || { echo PREPARE FAILED; exit 1; }
echo "prepared: $(tr '\n' ' ' < $W/prepare.log)"
job() { python $A/wide_probe.py $W $2 $3 $W/runs/$1.npz --L $4 --dim 256 --threads 5 > $W/runs/$1.log 2>&1; echo "done $1 $(grep -o 'epoch 12.*s ' $W/runs/$1.log | cut -c1-16) $(grep -o 'AUC.*' $W/runs/$1.log | tail -1)"; }
job frame_0 frame 0 32 & job gru_L16_0 gru 0 16 & job gru_L16_1 gru 1 16 & wait
job gru_L64_0 gru 0 64 & job gru_L64_1 gru 1 64 & wait
echo ALL DONE
