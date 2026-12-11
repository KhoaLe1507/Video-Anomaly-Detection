#!/bin/bash
# TASK2 Phase 1b: run all probes sequentially (most informative first). Skips probes that already finished.
cd /home/huynhvien/projects/VideoAnomaly
M=outputs/videomae_s_mae/mae/milestones
for spec in "v2_ep4800 $M/ep4800.pth" "v1_random none" "v2_ep3200 $M/ep3200.pth" "v2_ep2400 $M/ep2400.pth" "v2_ep1600 $M/ep1600.pth" "v2_ep0800 $M/ep0800.pth"; do
  set -- $spec
  [ -f outputs/videomae_s_mae/probes/$1/metrics.json ] && continue
  torchrun --standalone --nproc_per_node=2 -m src.vmae.finetune --config configs/videomae_s_probe.yaml --init $2 --tag $1 || exit 1
done
echo ALL_PROBES_DONE
