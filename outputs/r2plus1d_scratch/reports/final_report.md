# Final Report — R(2+1)D-18 on DoTA, trained 100% from scratch

Experiment `r2plus1d_scratch` · run 2026-11-20 14:31 → 2026-11-22 06:18 (+07) · report written 2026-11-22.
Every number below comes from files in `outputs/r2plus1d_scratch/` (paths are given). None are estimated or copied from other work.

> **Scope.** This is **supervised, frame-level binary classification**: input frames [t-7..t] → P(anomaly at frame t), trained with DoTA's per-frame labels.
> It is **not** the unsupervised VAD protocol of the original DoTA paper. It does no spatial localization and makes **no STAUC claim**.
> The published "R(2+1)D 81.5% AUC" (Simple-TAD, Table 2) is a different, very likely Kinetics-pretrained model. It is **not** a result of this experiment (see §7).

## 1. Result summary (TASK.md §10)

| Field | Result |
|---|---|
| Architecture | R(2+1)D-18 (torchvision `r2plus1d_18`, fc → 2 classes), 31,301,151 parameters, all trainable |
| Initialization | Random (`weights=None`; verified in preflight, see §3) |
| Pretrained weights | **None** (no checkpoint downloaded or loaded at any point) |
| Dataset | DoTA: 4,677 annotated videos; official train split 3,275 → 2,947 train / 328 val (video level); official test (`val_split.txt`) 1,402 videos |
| Total training time | **9.12 h** of training (`training_hours` 9.1177) over 30 epochs, plus ~3 min final evaluation |
| Epochs completed | **30 / 30** (70,530 optimizer steps, global batch 128) |
| Best validation AUC | **0.8279** at epoch 4 (0-based). Re-evaluated at selection time: 0.8280 |
| **Final test AUC** | **0.8179**, 95% CI [0.8082, 0.8280] (video-level bootstrap, 1,000 resamples) |
| **Final test AP** | **0.7640** |
| Peak VRAM | 9.24 GiB allocated per GPU (of 15.5 GiB), 2 × RTX 5060 Ti 16 GB |
| Throughput | 288.9 training clips/s (8×112×112, bf16, DDP on 2 GPUs) |
| Best checkpoint | `outputs/r2plus1d_scratch/checkpoints/best.pth` (epoch 4) |

**Primary metric:** frame-level AUC-ROC on the Simple-TAD frame set (test frames t ≥ 15, n = 121,717, 38.5% positive). This set is identical to Simple-TAD's `frame_level_anno_val.csv`.

**Test set, threshold 0.4374:** the threshold maximizes F1 on validation and was applied to test unchanged.

| Frame set | n | AUC | AP | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| Simple-TAD, t ≥ 15 (primary) | 121,717 | **0.8179** | **0.7640** | 0.6083 | 0.7768 | 0.6823 | 0.7216 |
| complete windows, t ≥ 7 | 132,933 | 0.8215 | 0.7500 | 0.5854 | 0.7755 | 0.6672 | 0.7251 |
| all frames | 142,747 | 0.8385 | 0.7494 | 0.5854 | 0.7743 | 0.6667 | 0.7435 |

Test confusion matrix, primary set (rows = ground truth, columns = predicted):

| | Predicted normal | Predicted anomaly |
|---|---|---|
| Normal | 51,450 | 23,426 |
| Anomaly | 10,456 | 36,385 |

Validation, same checkpoint and primary set: AUC 0.8280, AP 0.7828, F1 0.6997 (n = 29,018).
Sources: `reports/final_metrics_best.json`, `reports/experiment_summary.json`, `predictions/test/test_predictions_best.csv.gz`.

## 2. Final configuration

The resolved config is `outputs/r2plus1d_scratch/config.yaml`. The base config is `configs/r2plus1d_scratch.yaml`.

| Group | Setting |
|---|---|
| Input | 8 consecutive frames at 10 FPS (0.8 s), stride 1, window [t-7..t]. For t < 7 the window is padded by repeating frame 0. Each frame is resized to 128×128 (full frame, aspect ratio not kept) in the cache. |
| Train augmentation | Temporally consistent RandomResizedCrop to 112 (scale 0.5–1, ratio 3/4–4/3), horizontal flip p = 0.5, brightness/contrast jitter 0.2 (on GPU). |
| Eval preprocessing | Full 128×128 frame resized to 112 (no crop). |
| Normalization | Kinetics mean/std, used as constants only. No pretrained statistics or weights are involved. |
| Labels | `labels[t].accident_id > 0` (Simple-TAD convention). Train positive rate 0.325. |
| Optimizer | AdamW, lr 6e-4 (3e-4 × 128/64, linear scaling), weight decay 0.01, gradient clip 1.0. |
| Schedule | 2 warmup epochs, then cosine to 0 over 30 epochs. |
| Loss | Cross-entropy with inverse-frequency class weights. No label smoothing. |
| Batch | 64 per GPU × 2 GPUs = 128. DDP, bf16 autocast, channels_last_3d, no `torch.compile`. |
| Epoch | Every training window once per epoch: 300,970 windows, 2,351 steps. |
| Model selection | Best validation AUC on the primary frame set. Test evaluated once, after training. |
| Early stopping | Patience 6 in the original plan. Disabled from epoch 7 (see §6). |
| Seed | 42 (splits, initialization, sampler). |

Schedule choice: the Stage A benchmark (`reports/preflight.json`) compared settings.

- bs 64/GPU: 288 clips/s, 9.06 GiB.
- bs 96/GPU: 282 clips/s, 12.1 GiB.
- bs 128/GPU: out of memory.
- `torch.compile` with bs 64: +3.6% throughput.

Eager bs 64 was chosen. 30 epochs were estimated at 9.2 h, well within the 24 h budget with a 1 h reserve.

## 3. Pipeline verification (Stage A and data)

Dataset (`reports/dataset_validation.md`, `dataset_manifest.json`):

- The official Google Drive links return 404, and 0/184 YouTube sources still exist. Frames therefore come from the Kaggle mirror `uom200399g/dota-dataset`.
- 4,677/4,677 annotated videos are present. Annotation JSONs are byte-identical (SHA-256) to the official repository.
- All 503,702 labeled frames are present and decode at 1280×720. The ZIP CRC passed.
- Pixel identity with the original release cannot be proven, because no official checksums exist.

Preflight (`reports/preflight.json`):

- **Random init:**
  - Two models built with different seeds differ in 39/39 conv layers.
  - All BatchNorm weights equal 1 (default init).
  - The torch hub checkpoint directory is unchanged. It does not exist on this machine.
  - Training loss starts at 1.31 and is still ≈ 0.69 (chance) at step 150.
- **Data:**
  - No video overlap between train and val, or between test and train+val.
  - 0/2,000 label mismatches against official labels.
  - Window indices are correct (t = 20 → frames 13..20).
- **Training mechanics:**
  - Forward/backward runs with gradients reaching every parameter.
  - An overfit test on 64 clips goes from loss 0.948 to 4e-5, with 100% train accuracy.
- **Distributed evaluation:** contiguous shards plus gather, with an assertion against duplicate predictions.

## 4. Learning curves

Plots are in `outputs/r2plus1d_scratch/plots/`:

- `train_loss.png`, `val_loss.png`, `val_auc.png`, `lr_schedule.png`, `throughput.png`, `gpu_memory.png`
- `final_validation_{roc,pr,confusion}.png`, `final_test_{roc,pr,confusion}.png`

Raw data: `logs/epoch_metrics.csv` (per epoch), `logs/train_steps.csv` (every 50 steps), `logs/gpu_metrics.csv` (every 30 s).

| Epoch | LR | Train loss | Train AUC | Val loss | **Val AUC** | Val AP | Val F1 |
|---|---|---|---|---|---|---|---|
| 0 | 3.0e-4 | 0.634 | 0.692 | 0.536 | 0.7690 | 0.701 | 0.650 |
| 1 | 6.0e-4 | 0.564 | 0.775 | 0.535 | 0.7852 | 0.726 | 0.662 |
| 2 | 6.0e-4 | 0.529 | 0.809 | 0.476 | 0.8133 | 0.762 | 0.689 |
| 3 | 5.9e-4 | 0.499 | 0.835 | 0.471 | 0.8210 | 0.766 | 0.699 |
| **4** | 5.8e-4 | 0.472 | 0.854 | 0.477 | **0.8279** | 0.783 | 0.700 |
| 5 | 5.7e-4 | 0.446 | 0.872 | 0.463 | 0.8216 | 0.784 | 0.704 |
| 6 | 5.5e-4 | 0.422 | 0.887 | 0.467 | 0.8187 | 0.784 | 0.697 |
| 7 | 5.3e-4 | 0.392 | 0.904 | 0.474 | 0.8255 | 0.790 | 0.706 |
| 8 | 5.1e-4 | 0.369 | 0.916 | 0.555 | 0.8242 | 0.780 | 0.704 |
| 9 | 4.9e-4 | 0.342 | 0.928 | 0.524 | 0.8203 | 0.763 | 0.702 |
| 10 | 4.6e-4 | 0.317 | 0.938 | 0.515 | 0.8275 | 0.787 | 0.700 |
| 12 | 4.0e-4 | 0.269 | 0.956 | 0.590 | 0.8181 | 0.776 | 0.704 |
| 14 | 3.3e-4 | 0.227 | 0.968 | 0.627 | 0.8230 | 0.783 | 0.704 |
| 16 | 2.7e-4 | 0.190 | 0.977 | 0.677 | 0.8165 | 0.763 | 0.698 |
| 18 | 2.0e-4 | 0.159 | 0.984 | 0.748 | 0.8067 | 0.761 | 0.693 |
| 20 | 1.4e-4 | 0.130 | 0.989 | 0.788 | 0.8065 | 0.758 | 0.696 |
| 22 | 8.8e-5 | 0.108 | 0.993 | 0.866 | 0.8054 | 0.756 | 0.694 |
| 24 | 4.6e-5 | 0.091 | 0.995 | 0.929 | 0.8094 | 0.760 | 0.695 |
| 26 | 1.7e-5 | 0.080 | 0.996 | 0.974 | 0.8056 | 0.757 | 0.693 |
| 28 | 1.9e-6 | 0.074 | 0.996 | 1.012 | 0.8072 | 0.761 | 0.695 |
| 29 | 0 | 0.073 | 0.996 | 1.003 | 0.8062 | 0.759 | 0.694 |

Even epochs from 12 on are shown here. All 30 rows are in `logs/epoch_metrics.csv`. The LR column is the learning rate at the end of each epoch.

## 5. Convergence discussion

- **Fast initial learning.** Validation AUC reaches 0.769 after the first full pass (300k clips) and 0.828 after five passes (~1.5 M clips). The model learns coarse motion cues quickly: camera shake, sudden braking, and vehicles filling the frame.
- **Early peak, then overfitting.** Validation AUC peaks at epoch 4, when LR is still near its maximum (5.8e-4). It stays in a 0.818–0.828 band until epoch 14, then drifts down to ≈ 0.806. Meanwhile:
  - training AUC rises from 0.854 to 0.996;
  - training loss falls from 0.47 to 0.07;
  - validation loss more than doubles, from a minimum of 0.463 at epoch 5 to ≈ 1.0.

  This is classic memorization of a small training set (2,947 clips from 186 source videos) by a 31 M-parameter network with no pretraining, no dropout, and mild augmentation.
- **Low-LR phase does not help.** The cosine tail (epochs 20–29, LR < 1.5e-4) did not recover validation AUC. This was checked deliberately by disabling early stopping (§6). With patience 6, training would have stopped after epoch 10 and selected the **same** checkpoint (epoch 4). The extra ~6 GPU-hours confirm that longer training does not help in this configuration.
- **Val/test agreement.** Test AUC (0.818) is 1 point below validation (0.828), consistent with selection on validation only. Validation is noisy: epoch-to-epoch changes of ±0.005 sit inside the test CI width (±0.01), so the exact best epoch (4 vs 7 vs 10) is not meaningful.
- **Implications for a next run:**
  - Regularize more: stronger augmentation, dropout before fc, larger weight decay.
  - Use a shorter schedule (~8–10 epochs).
  - Raise input resolution (§8 shows that small, distant non-ego accidents are the main failure mode).
  - Run several seeds, since this report has a single seed (seed variance is not measured).

## 6. Deviations from the plan and from the original paper

| # | Deviation | Reason / effect |
|---|---|---|
| 1 | Frames from a third-party Kaggle mirror, not the official Drive | Official links are dead. Validated against official annotations (§3). |
| 2 | Validation = 10% of official train videos (seeded, video level) | DoTA has no official validation split. The official test split is used only once, at the end. Train set is 11% smaller than in works that train on the full train split. |
| 3 | 128×128 full-frame cache (aspect squashed), input 8×112×112 | Data-loading speed within the 24 h budget. Paper-style inputs (e.g. 16×224) were not tested. |
| 4 | Training paused by the user after epoch 3 (2026-11-20 15:47) and resumed 2026-11-21 22:22 from `last.pth` (epoch boundary) | No lost or repeated work. Discarded duplicate log row: `logs/train_steps_discarded_after_pause_2026-11-20.csv`. |
| 5 | Early stopping disabled from epoch 7, step 543 (`--set train.early_stopping_patience=0`), with the user's approval | Decided from validation curves only. Training was stopped by SIGTERM and resumed mid-epoch from `last.pth` (global step 17,000). About 150 steps that were never checkpointed were re-run, so no sample was counted twice. Duplicate log rows: `logs/train_steps_discarded_after_restart_2026-11-21.csv`. `training_hours` excludes those ~1–2 min. Patience 6 was never reached before the change (counter = 2), so selection is unaffected. |
| 6 | torchvision `r2plus1d_18` instead of the authors' VMZ code | Same architecture (factorized 1×d×d + t×1×1 convolutions, parameter-matched mid-channels, 45-channel factorized stem). VMZ's PyTorch code itself imports these torchvision blocks and only ships R(2+1)D-34/152. |
| 7 | Task and training regime differ from the R(2+1)D paper | The paper trains action recognition on Kinetics (~240k videos, 400 classes, clip-level labels, SGD). Here: 2-class, per-frame, causal windows, DoTA (~3k videos), AdamW + cosine, bf16, DDP. |
| 8 | Single run (seed 42) | Only test-set sampling uncertainty is quantified (bootstrap CI). Training-seed variance is not. |

## 7. Comparison with published results

Full provenance is in `reports/comparison_sources.md`. The evaluation **protocol** is the same as Simple-TAD's:

- official `val_split.txt` as test (1,402 videos);
- frames t ≥ 15;
- labels `accident_id > 0`;
- frame-level AUC-ROC pooled over all frames.

**Training conditions are not the same.**

| Model | Init | Input | DoTA AUC-ROC | Source |
|---|---|---|---|---|
| **R(2+1)D-18, this run** | **random** | 8×112² | **81.8** [80.8, 82.8] | this report |
| R(2+1)D (likely PyTorchVideo `r2plus1d_r50`, 27 M params, see below) | likely Kinetics-400 pretrained | 16×224² | 81.5 | Simple-TAD Table 2 (Orlova et al., ICCVW 2025, arXiv:2507.09338) |
| MOVAD | pretrained | — | 82.2 | Simple-TAD Table 2 |
| VideoMAE ViT-S / B / L | Kinetics-400 VideoMAE | 16×224² | 83.7 / 86.3 / 88.2 | Simple-TAD MODEL_ZOO |
| DAPT-VideoMAE ViT-S / B / L | Kinetics + driving-domain DAPT | 16×224² | 86.4 / 87.9 / 88.4 | Simple-TAD Table 2 |

Notes:

1. **The 81.5% is not our result.**
   - Simple-TAD reuses CycleCrash's implementation. CycleCrash's code (`src/get_model.py`) loads `torch.hub.load('facebookresearch/pytorchvideo', 'r2plus1d_r50', pretrained=True)`, a 50-layer bottleneck R(2+1)D with 2048-d features, pretrained on Kinetics-400.
   - Its size without the classifier (~27 M) matches the 27 M in Simple-TAD Table 2.
   - This identification is an inference. Simple-TAD's supplementary material (HTTP 403) was not read.
   - Either way it is a different network (depth, block type, width), a different input size (16×224² vs 8×112²), and most likely a different initialization.
2. **Checkpoint selection differs.**
   - In Simple-TAD's code (`datasets_frame.py`, `build_frame_dataset`), the DoTA "validation" and "test" sets are both `val_split.txt`. Their numbers are best-over-epochs on the evaluation split, which is optimistically biased.
   - This run selects on held-out training videos and evaluates test once.
3. **Same level, but not "as good".** 81.8 vs 81.5 is not a statistically meaningful difference: 81.5 lies inside our 95% CI. It also does not compare like-for-like R(2+1)D implementations.

   The defensible statement: *under the same evaluation protocol, a from-scratch R(2+1)D-18 with a smaller input and stricter model selection reaches an AUC in the range of Simple-TAD's R(2+1)D baseline, and 2–7 points below pretrained video foundation models.*
4. **Prior-work rows not verified.** Rows marked † in Simple-TAD Table 2 (TTHF 84.7, PromptTAD 83.9, ISCRTAD 86.2) are copied there from prior work. Their protocols were not verified here.
5. **Original DoTA paper not comparable.** The original DoTA paper (Yao et al., arXiv:2004.03044) evaluates **unsupervised** VAD (AUC and STAUC). Those numbers are a different task setting.
6. **Benchmark property: shared YouTube sources.** DoTA clips are cut from ~180 long YouTube videos. In the **official** split, 1,399/1,402 test clips come from a source video that also has clips in train (our validation: 326/328). The benchmark therefore measures generalization to new incidents from mostly familiar sources (recording style, camera type, overlays), not to new sources. This applies equally to all methods evaluated on the official split. It may narrow the gap between small scratch models and pretrained models, compared with a cross-source or cross-dataset evaluation (e.g. DoTA → DADA-2000).

## 8. Per-category analysis (test set, primary frame set)

Script: `tools/per_class_analysis.py`. Output: `reports/per_class_test_best.csv`.

- Groups come from the official annotations.
- AUC within a group uses only that group's videos.
- 95% CIs come from a video-level bootstrap.
- P/R/F1 use the validation threshold.

This is post-hoc analysis of the already-selected model and was not used for any selection.

| Group | Videos | AUC [95% CI] | F1 |
|---|---|---|---|
| **Ego-involved** | 805 | **0.860** [0.849, 0.870] | 0.725 |
| **Non-ego** | 597 | **0.758** [0.741, 0.776] | 0.622 |
| Day | 1,214 | 0.819 [0.810, 0.829] | 0.682 |
| Night | 188 | 0.814 [0.785, 0.841] | 0.683 |

| Accident type | Videos | AUC [95% CI] | Ego | Non-ego |
|---|---|---|---|---|
| oncoming | 134 | 0.844 [0.804, 0.879] | 0.852 | 0.815 |
| turning | 485 | 0.840 [0.822, 0.857] | 0.870 | 0.798 |
| moving_ahead_or_waiting | 194 | 0.819 [0.795, 0.842] | 0.867 | 0.740 |
| leave_to_left | 99 | 0.819 [0.791, 0.847] | 0.883 | 0.750 |
| obstacle | 36 | 0.811 [0.755, 0.861] | 0.830 | 0.799 |
| lateral | 236 | 0.802 [0.776, 0.825] | 0.848 | 0.717 |
| pedestrian | 39 | 0.793 [0.743, 0.845] | 0.808 | 0.782 |
| start_stop_or_stationary | 28 | 0.788 [0.710, 0.852] | 0.849 | 0.735 |
| leave_to_right | 118 | 0.781 [0.746, 0.814] | 0.858 | 0.725 |
| unknown | 33 | 0.727 [0.655, 0.791] | 0.744 | 0.732 |

- **Ego vs non-ego is the dominant effect.** The gap is 10 AUC points with non-overlapping CIs, and ego > non-ego holds in every accident type.
  - Ego accidents produce whole-frame cues: camera shake, abrupt stops, rotation.
  - Non-ego accidents occupy a small region, only a few dozen pixels after the 1280×720 → 112×112 resize.
  - The weakest cell is lateral / non-ego (0.717).
- **Day vs night shows no meaningful difference.**
- **Small categories are not reliably ranked.** obstacle, pedestrian, start_stop and unknown have fewer than 40 test videos and CI half-widths up to ±0.07.

## 9. Reproducibility and artifacts

- Commands are in `README.md`. To resume this run, use `--resume --set train.early_stopping_patience=0`.
- Environment: Python 3.12.14, torch 2.14.0+cu130, torchvision 0.29.0+cu130, CUDA 13.0, cuDNN 9.24, driver 595.99.02. Pinned versions are in `requirements.txt`.
- Checkpoints:
  - `checkpoints/best.pth` (epoch 4)
  - `checkpoints/last.pth` (end of epoch 29)
  - `checkpoints/periodic/` (epochs 20, 25, 30 in 1-based naming)
  - All carry `origin="scratch_run"`, the full config, and optimizer/scheduler/RNG state.
- Predictions:
  - `predictions/validation/val_epoch000..029.csv.gz` (every epoch)
  - `predictions/validation/validation_predictions_best.csv.gz`
  - `predictions/test/test_predictions_best.csv.gz`
  - Columns: video_id, frame_id, timestamp, ground_truth, anomaly_score.
- Splits: `splits/{train,val,test}_videos.txt`.
- GPU computation is not bitwise deterministic (cuDNN, DDP all-reduce). Re-running gives statistically equivalent, not identical, results. For example, the best checkpoint's validation AUC was 0.82785 when logged and 0.82800 when re-evaluated.

## 10. Limitations

- Single training seed.
- Third-party frame source (validated against annotations, but not pixel-verified).
- Low input resolution with squashed aspect ratio.
- Train/test share YouTube sources (an official-split property).
- The architecture of Simple-TAD's R(2+1)D is inferred, not confirmed.
- No cross-dataset evaluation.
