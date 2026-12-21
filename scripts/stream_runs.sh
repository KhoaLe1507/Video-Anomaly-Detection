#!/bin/bash
# One run of the paper's main table.  bash scripts/stream_runs.sh <name>      (teacher first: the others distil from it)
set -e
NOCLOCK_OFF="train.age_balance=false train.reset_prob=0 loss.rank_position=0"
case "$1" in
  teacher)      A="model.bidirectional=true model.causal_encoder=false loss.distill=0" ;;   # offline upper reference
  full)         A="" ;;
  wo_anticlock) A="$NOCLOCK_OFF" ;;                                                          # main claim
  wo_memory)    A="model.memory=false model.gru=false" ;;
  wo_align)     A="model.memory=lagged" ;;                                                   # same cell in the past, no alignment
  ema)          A="model.memory=ema" ;;                                                      # optional: running averages instead
  wo_region)    A="model.region=false loss.region=0" ;;
  wo_phase)     A="model.phases=2 loss.distill=0" ;;                                         # compare with wo_distill: the teacher has 3 phases
  wo_distill)   A="loss.distill=0" ;;
  res112)       A="data.input_size=112 loss.distill=0" ;;                                    # compare with wo_distill
  encoder)      A="model.memory=false model.gru=false model.region=false model.phases=2 loss.region=0 loss.rank_boundary=0 loss.distill=0 $NOCLOCK_OFF" ;;
  *) echo "unknown run $1"; exit 1 ;;
esac

python -m src.stream.train --config configs/stream_full.yaml --set output_dir=outputs/stream_v2/$1 $A "${@:2}"
