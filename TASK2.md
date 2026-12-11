# TASK 2: VideoMAE-S on DoTA — Self-Supervised MAE Pretraining From Scratch, Then Fine-Tuning

Follow-up to `TASK.md` (R(2+1)D-18 from scratch, finished 2026-11-22: test AUC 0.8179, all-frames 0.8385,
`outputs/r2plus1d_scratch/reports/final_report.md`).

Goal: get the most out of the Simple-TAD approach (plain Video ViT plus masked video modeling) **without any
pretrained weights**. We run the MAE pretraining ourselves from random initialization, then fine-tune on DoTA frame
labels.

Everything in `TASK.md` still applies (logging, checkpoints, plots, evaluation protocol, honesty rules,
deliverables), except where §2 says otherwise.

Self-pretraining and fine-tuning on the same dataset is standard practice. It is the main setting of MAE (IN-1K → IN-1K)
and of VideoMAE (K400 → K400; UCF101/HMDB51 self-pretraining, the "data-efficient learner" result). The expected gain
here may be smaller than on UCF/HMDB, because DoTA already has dense frame-level labels. The V1 control (§4) measures it.

---

## 1. References
- VideoMAE (Tong et al., NeurIPS 2022): https://github.com/MCG-NJU/VideoMAE. Architecture definitions only.
- Simple-TAD (Orlova et al., ICCVW 2025, arXiv:2507.09338): https://github.com/tue-mps/simple-tad
  - `modeling_pretrain.py`, `modeling_finetune.py`
  - Fine-tuning recipe: `jobs/finetune/VideoMAE-S_DoTA.sh`
  - DAPT schedule: `jobs/dapt/*.sh`, `TRAIN.md`
- Simple-TAD DoTA AUC (`MODEL_ZOO.md`). For reference only, not comparable: all are pretrained by others, use 224²,
  and select checkpoints on the evaluation split.

| Init | ViT-S | ViT-B | ViT-L |
|---|---|---|---|
| VideoMAE K400 1600 ep | 83.7 | 86.3 | 88.2 |
| DAPT (BDD100K + CAP-DATA) | 86.4 | 87.9 | 88.4 |

  Takeaways: in-domain driving data (DAPT) gives +2.7 for ViT-S, and model size (S → B) gives +2.6.

## 2. Constraints (relaxed vs TASK.md, for this method only)
| Item | TASK.md | TASK2 |
|---|---|---|
| Pretrained weights or features | Forbidden | **Still forbidden.** Random init for every learned component |
| Training budget | 24 h | **48 h** total, covering MAE pretraining, all probes and pilots, fine-tuning and the V1 control |
| Data | DoTA only | DoTA by default. **External data allowed only if Gate A (§5) passes** |
| Test set | Final evaluation only | Unchanged. Never used for any selection, gate or hyperparameter |

**Frugality rule:** the extra time, the external data, the higher resolution and the larger model are used **only when
a val-based measurement shows real improvement potential** (§5). Each gate decision and its numbers are logged in
`outputs/videomae_s_mae/reports/gate_decisions.md`.

Resources at planning time:
- 2× RTX 5060 Ti 16 GB. GPU 1 is sometimes used by the user's efficient-vla job; never stop it, use the free GPU(s).
- About 16 GB free disk. Reuse `data/DoTA/cache_128`; create no new large cache unless a gate passes.

Open points to confirm with the user:
1. Is the 48 h measured as wall-clock time, or as actual GPU training time?
2. If Gate A passes, may the 3 R(2+1)D `periodic/` checkpoints (~1.1 GB) be deleted?
3. For Gate A: does the user have, or can they create, a BDD100K account? The agent will not register on the user's behalf.

## 3. Architecture (vs Simple-TAD)
The network is the same ViT-S VideoMAE as Simple-TAD. Verified against their `modeling_*.py` and job scripts.

**Same as Simple-TAD:**

| Component | Simple-TAD VideoMAE-S | TASK2 |
|---|---|---|
| Encoder | ViT-S/16: dim 384, 12 layers, 6 heads, MLP ×4, qkv bias, LayerNorm eps 1e-6, ~22M params | Same |
| Tubelet | 2 frames × 16×16 px | Same (default) |
| Positional embedding | Fixed sin-cos | Same |
| Head | Mean pooling + `fc_norm` + Linear(384→2) | Same |
| MAE decoder | 4 layers, dim 192, 3 heads (discarded after pretraining) | Same |
| Masking / target | Tube masking, normalized-pixel target | Same |
| Temporal input | 16 frames at 10 FPS | Same |
| Fine-tune recipe | AdamW lr 1e-3, layer decay 0.6, drop path 0.2, wd 0.05, RandAug m6-n3, cosine, 5 warmup epochs | Same |

**Different from Simple-TAD:**

| Item | Simple-TAD | TASK2 |
|---|---|---|
| **Initialization** | VideoMAE K400 MAE checkpoint (+ DAPT) | **Random**, then self-run MAE on DoTA-train. This is the main difference; it is about data and compute, not architecture |
| Resolution | 224² → 8×14×14 = 1568 tokens | **112²** → 8×7×7 = 392 tokens by default. Gate B can raise it |
| Mask ratio | 0.75 in DAPT (VideoMAE's original K400 run used 0.9) | **0.9** (VideoMAE from-scratch setting). 0.75 may be piloted |
| MAE scale | K400 1600 ep (~240k videos) + DAPT (~12/20 ep × 1M samples) | 3200–4800 ep × 2,947 videos |
| Batch / infra | Batch 56 on 1 GPU, DeepSpeed | DDP on 2 GPUs, bf16. Batch fixed after preflight, LR scaled accordingly |
| Checkpoint selection | On the test split (`val_split.txt`) | On a val split held out from train |

## 4. Data, labels, splits (identical to TASK.md)
- **Splits:** official train (3,275) → 2,947 train / 328 val (same seed-42 split as TASK.md). Official test
  (`val_split.txt`, 1,402 videos) is used once, at the end.
- **Phase 1 (MAE):**
  - Uses **DoTA-train only**: 2,947 videos, ~301k frames from `cache_128`, **no labels**.
  - 1 epoch = each video sampled once (one random 16-frame clip).
  - No val, no test, no external data in Phase 1. Phase 1 is the pure "DoTA only, from scratch" baseline that every later addition must beat.
- **Fine-tuning:**
  - Label of frame t = `labels[t].accident_id > 0`.
  - Input = the 16-frame window [t-15..t] at 10 FPS; frame 0 is repeated for t < 15. The target is the label of the last frame.
- **Primary metric:** frame AUC-ROC on the Simple-TAD frame set (test frames t ≥ 15, 121,717 frames). Also report all frames and t ≥ 7.
- **Thresholded metrics:** P/R/F1/confusion at the F1-optimal threshold chosen on val.
- **Never used:**
  - The 203 unannotated DoTA clips: small (23k frames) and all share YouTube sources with test clips.
  - DADA-2000: reserved for a possible cross-dataset evaluation.

## 5. Phases and gates
| # | Phase | Content |
|---|---|---|
| 0 | **Preflight** (~1 h) | See the checklist below |
| 1 | **MAE on DoTA-train** | 90% tube masking, 16×112², patch 16, AdamW + cosine. Length in **epochs** (below). Weights-only milestone checkpoints plus a resumable `last.pth` |
| 1b | **Probes** (~4 h) | From each MAE milestone: a short fine-tune (~1 h, fixed recipe) → val AUC, val predictions, ego/non-ego AUC. **Plus one V1 probe** (same recipe, random init). Track MAE reconstruction loss on held-out val clips at each milestone. Save metrics and predictions only, no models |
| D | **Gate decision point** | Gates A, B and C are decided **once**, right after Phase 1b, using the rules below |
| P | **Pilots** (only for triggered gates) | See "Pilot protocol" below |
| L | **Long MAE in the winning configuration** (only if a pilot is adopted) | E.g. 224², external data or ViT-B. Schedule fixed from preflight numbers |
| 2 | **Full fine-tune (V2)** | Simple-TAD recipe (§3), class-weighted CE, bf16, DDP. `best.pth` chosen by val AUC |
| 3 | **Control V1** | Same architecture, recipe and schedule as the final V2, **random init with no MAE** |
| 4 | **Test once and report** | §7 |

**Phase 0 (preflight) checklist:**
- Build the ViT-S/16 video MAE with random init.
- Check the parameter count (encoder ~22M) against §3.
- Check data flow and tube masking.
- Overfit a tiny batch.
- Save reconstruction images.
- Benchmark MAE and fine-tune throughput and VRAM on 1 and 2 GPUs for these configurations:
  - 16×112²/p16 (default)
  - 16×112²/p8
  - 16×224²/p16, using an on-the-fly JPEG pipeline from the original frames
  - ViT-B at 16×112²/p16
- Then fix the Phase 1 schedule (3200 or 4800 epochs) and the 48 h allocation from measured numbers.

**Phase 1 length (MAE epochs).**
- VideoMAE references: about 3200 epochs for UCF101 (9.5k videos) and about 4800 for HMDB51 (3.5k videos). HMDB51 is the closest in size to DoTA-train.
- **Target 3200 epochs, cap 4800** (≈ 9.4M and 14.1M clips).
- The cosine schedule length is **fixed before the run starts**. Extending a finished cosine schedule is not allowed. Rule:
  - If preflight shows 4800 epochs fit in ≤ ~15 h, schedule **4800 epochs**. Milestones: 800 / 1600 / 2400 / 3200 / 4800.
  - Otherwise schedule **3200 epochs**. Milestones: 800 / 1600 / 2400 / 3200.
- Mid-schedule milestones still have a high LR. Their probe AUC **underestimates** a completed run of the same length. Use probes for trends only.
- Estimated MAE wall-clock at 112²/p16 on 2 GPUs (to be replaced by measured numbers):

| MAE throughput | 3200 ep | 4800 ep |
|---|---|---|
| ~1000 clips/s | ~2.6 h | ~4 h |
| ~400 clips/s | ~6.5 h | ~10 h |
| ~200 clips/s (data-loader bound) | ~13 h | ~20 h |

**Fine-tune length (Phases 2 and 3):**
- About 2.5M samples, matching Simple-TAD's 50 epochs × 50K. This is ~8 passes over the ~301k train windows.
- `best.pth` is chosen on val. Longer training is not expected to help: R(2+1)D peaked at epoch 4.

**48 h allocation (planned; revised after preflight).**

| Item | Scenario A: fast MAE at 112² | Scenario B: slow MAE at 112² |
|---|---|---|
| Phase 0 preflight | 1 h | 1 h |
| Phase 1 MAE 112² on DoTA (3200–4800 ep) | ~4–6 h | ~15–20 h |
| Phase 1b probes (incl. V1 probe) | ~4 h | ~4 h |
| Pilots for triggered gates | ~6 h | ~4 h (one gate only) |
| Long MAE in the adopted configuration | ~19 h | (none) |
| Phase 2 V2 fine-tune | ~4 h | ~4 h |
| Phase 3 V1 control | ~4 h | ~4 h |
| Phase 4 test + report | 1 h | 1 h |
| Reserve | ~5 h | ~6 h |

If no gate is triggered or adopted, the unused time is simply not spent.

### Gate rules (evaluated once at decision point D)

All comparisons are **paired on the same 328 val videos**. Uncertainty is a **paired video-level bootstrap**
(1000 resamples) of ΔAUC.

**Gate A: external unlabeled data.** Triggered if **any** of:
- **A1. Probes still rising:** the last milestone beats the previous one by ≥ 0.5 AUC points, with P(Δ > 0) ≥ 0.8.
  Pretraining is still helping, but more epochs on DoTA only repeat the same data.
- **A2. MAE overfits:** val reconstruction loss rises at 2 consecutive milestones, or exceeds train loss by ≥ 10%.
- **A3. DoTA-only MAE does not help:** the best V2 probe is not better than the V1 probe (the 90% CI of Δ contains 0).

Data priority, following Simple-TAD's DAPT finding that in-domain data matters most:
1. **BDD100K** driving videos. Needs the user's account (open point 3).
2. **Kinetics-400 subset** via the public CVDF mirror, as a fallback if BDD100K is unavailable. Download tar by tar, convert to 112², delete the raw files.
3. CAP-DATA, last. It contains accident videos and its download links are uncertain.

External labels are never used. Keep at most ~8–10 GB of converted clips.

Two variants to pilot:
- (a) Continue MAE from the Phase 1 checkpoint on DoTA-train + external data (DAPT-style).
- (b) MAE from scratch on the mixture.

**Gate B: spatial resolution.** Triggered if **any** of:
- **B1. Errors concentrate where spatial detail matters:** in the best probe, the ego vs non-ego AUC gap is ≥ 5 points.
  For R(2+1)D it was 0.860 vs 0.758; non-ego accidents are often small and far away.
- **B2. Probes have saturated** (A1 not met) but budget remains. Resolution is then the remaining lever.

Candidates:
- **16×224²/p16** (Simple-TAD setting; needs the JPEG pipeline).
- **16×112²/p8**: same 1568-token grid as Simple-TAD, reuses `cache_128`, no extra disk; less true pixel detail.

**Gate C: model size (ViT-B).** Triggered if probes saturated (A1 not met) and the budget allows ViT-B's ~3–4× compute.
- Simple-TAD shows +2.6 for S → B, and VideoMAE's small-dataset self-pretraining results use ViT-B.
- Gates B and C compete for the same budget. The pilots decide which wins; they are combined only if the budget allows.

**Prerequisites before any pilot:**
- **Budget:** the projected schedule must still fit within the remaining 48 h budget. It covers:
  - Long MAE in the new configuration (≥ 1600 epochs)
  - V2 fine-tune
  - V1 control
  - Test and report
  - ≥ 3 h reserve
- **Gate A only:** data must be obtainable, and free disk must be ≥ the required size + 3 GB (check `df` first).

### Pilot protocol
- Use equal MAE epochs, with the same short fine-tune recipe as the probes.
- Use the same val videos and a paired bootstrap.
- **Adopt** a new configuration only if the **90% CI of ΔAUC lies entirely above 0**.
- If several pilots are adopted, prioritize by **ΔAUC per GPU-hour**. Combine them only if the budget allows.

## 6. Logging, checkpoints, outputs
- **Output dir:** `outputs/videomae_s_mae/` with subdirectories `mae/`, `probes/`, `pilots/`, `finetune_v2/`,
  `control_v1/`, `reports/`, `plots/`.
  - Never write into `outputs/r2plus1d_scratch/`.
- **Logging:** same as TASK.md §7, i.e. step CSV, epoch CSV, `experiment_summary.json`, automatic plots, mid-epoch resume.
  - MAE adds reconstruction-loss curves (train and held-out val clips) and periodic reconstruction images.
- **Checkpoints:** `last.pth` (with optimizer) for resume, and weights-only milestone and best checkpoints. Probes and pilots keep metrics and val predictions only.
- **Disk:**
  - Phases 0–1b need ~1 GB (checkpoints only; no new data). A ViT-S + decoder checkpoint is ~95 MB weights-only and ~290 MB with optimizer.
  - Recheck `df` before every gate.

## 7. Evaluation and final report
- Evaluate V2 `best.pth`, and V1 `best.pth` as the control, on test exactly once.
- Use the same frame sets, threshold rule, bootstrap CIs and per-category analysis (`tools/per_class_analysis.py`) as TASK.md.
- **Report table:**

| Field | Result |
|---|---|
| Architecture | ViT-S/16 VideoMAE (or the gate-selected variant), resolution / patch |
| Initialization | Random, then self-run MAE |
| Pretrained weights | None |
| MAE data | DoTA-train (+ external only if Gate A adopted) |
| Fine-tune data | DoTA |
| Total training time (MAE / probes / pilots / fine-tune / V1) | Measured |
| Best validation AUC (V2, V1) | Measured |
| Final test AUC / AP (V2, V1) | Measured |
| Peak VRAM, throughput | Measured |
| Best checkpoint | Path |

- **Comparisons:**
  - Direct (same protocol): R(2+1)D-18 from scratch, 0.8179.
  - Reference only, with caveats: the Simple-TAD numbers in §1.
- **Required discussion:**
  - The MAE gain (V2 vs V1).
  - The MAE curve from Phase 1b.
  - Every gate decision and its evidence.
  - Deviations from Simple-TAD (§3).
  - Limitations: the K400-scale pretraining cannot be reproduced within 48 h on 2 GPUs.
- Never fabricate numbers. Report failures and negative results as they are.

## 8. Execution order
1. Confirm the open points in §2.
2. Phase 0 preflight → report measured throughput, fix the Phase 1 schedule (3200 or 4800 epochs) and the 48 h allocation.
3. Phase 1 MAE → Phase 1b probes (including the V1 probe).
4. Decision point D → pilots for triggered gates → long MAE in the adopted configuration (if any).
5. Phase 2 V2 fine-tune → Phase 3 V1 control.
6. Phase 4: single test evaluation, final report, README update.
