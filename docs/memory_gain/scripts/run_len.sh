#!/bin/bash
# Sequence-length probe: GRU on frozen R(2+1)D features, L = 16 / 64 (L = 32 already in outputs/external/whr/runs).
cd "$(dirname "$0")/../../.." || exit 1
R=outputs/external/whr; O=$R/len; mkdir -p $O
job() { python tools/whr_probe.py $R gru $2 $O/$1.npz --L $3 --epochs $4 --threads 5 > $O/$1.log 2>&1; echo "done $1 $(grep -o 'AUC.*' $O/$1.log | tail -1)"; }
job gru_L16_0 0 16 12 & job gru_L16_1 1 16 12 & job gru_L16_2 2 16 12 & wait
job gru_L64_0 0 64 12 & job gru_L64_1 1 64 12 & job gru_L64_2 2 64 12 & wait
job gru_L64_6ep_0 0 64 6
echo ALL DONE
