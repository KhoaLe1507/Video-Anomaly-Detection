
## Phase 1b probe recipe (fixed 2026-11-24 07:58, before any probe result)
- Probe = src/vmae/finetune.py + configs/videomae_s_probe.yaml, identical for every probe; only --init differs.
- 1.2M samples (9,375 steps × global batch 128, ~35 min at 590 clips/s measured), lr 1e-3, warmup 10%, cosine → 1e-6,
  wd 0.05, drop path 0.1, crop scale 0.5–1 + hflip (no RandAug in probes), class-weighted CE, final-step val metrics.
- Layer decay 0.6 for MAE-initialised encoders (Simple-TAD); **1.0 for the V1 random-init probe**, because 0.6^13 ≈ 1e-3
  would effectively freeze random low layers and make V1 artificially weak. Same choice will be used for the Phase 3 V1 control.
- Order: ep4800, V1, ep3200, ep2400, ep1600, ep0800. Test split not read.

## Decision point D (2026-11-24 12:06) — val only, paired video bootstrap (1000)

| probe | val AUC | 90% CI | ego | non-ego |
|---|---|---|---|---|
| v2_ep0800 | 0.7672 | [0.7478, 0.7847] | 0.8332 | 0.6636 |
| v2_ep1600 | 0.7771 | [0.7577, 0.7957] | 0.8358 | 0.6858 |
| v2_ep2400 | 0.7778 | [0.7573, 0.7965] | 0.8441 | 0.6780 |
| v2_ep3200 | 0.7712 | [0.7488, 0.7914] | 0.8389 | 0.6750 |
| v2_ep4800 | 0.7740 | [0.7535, 0.7937] | 0.8398 | 0.6768 |
| v1_random | 0.6057 | [0.5837, 0.6277] | 0.6518 | 0.5330 |

- v2_ep4800_vs_v2_ep3200: {'delta': 0.002828196843445374, 'ci90': [-0.00491320617674626, 0.01029958371009196], 'p_gt0': 0.722}
- v2_ep2400_vs_v1_random: {'delta': 0.17211275228727485, 'ci90': [0.14891798729477632, 0.19426223418257513], 'p_gt0': 1.0}

- A1_probes_still_rising: **False**
- A2_mae_overfit: **False**
- A3_mae_not_helping: **False**
- B1_ego_gap_ge_5pt: **True**
- B2_saturated: **True**
- C_vitb_candidate: **True**
