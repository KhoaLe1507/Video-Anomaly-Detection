# Final Report — TIME-VAD on DoTA, trained 100% from scratch (no pretrained weights)

Experiment `time_vad_scratch`.

- **Run:** Colab A100 40 GB, 2026-12-14 12:42 → 23:01 UTC.
- **Report written:** 2026-12-15.
- **Sources:** every number comes from files under `outputs/time_vad_scratch/`. File paths are given in each section.
- **Reproduce the figures:** `python tools/timevad_report_plots.py`.
- **Paper analysis done before training:** `reports/paper_analysis.md`.

> **Scope.**
> - TIME-VAD (Mishra et al., IEEE T-ITS 2025) depends on frozen CLIP ViT-L/14-336 features and CLIP text anchors. Both are pretrained, so both had to be replaced.
> - The official TIME-VAD head, loss and evaluation code are used unchanged (repo commit `4300de9`). Only the pretrained parts were swapped out.
> - No spatial localization or STAUC is claimed.
> - The paper's 94.44 is **not** a result of this experiment. Section 6 explains why that number is not comparable.

## 1. Result summary

| Field | Result |
|---|---|
| Architecture | Stage 1: R(2+1)D-18 encoder with a 768-d embedding (31,695,647 params), trained on DoTA frame labels. Stage 2: the official TIME-VAD head (DTCA + MLP 512-128-1, 21,241,985 params) on frozen 10-crop encoder features. |
| Initialization | Random everywhere (`weights=None`; official xavier `weight_init` for the head) |
| Pretrained weights | **None.** No CLIP, no Kinetics, no ImageNet. Text anchors are replaced by k-means centroids of our own features (27 positive, 19 negative). |
| Dataset | DoTA. Official train 3,275 → 2,947 train / 328 val (video level). Official test 1,402 videos, 142,747 frames. |
| Total training time | Encoders 5.90 h (full 1.97, fold0 1.99, fold1 1.94). Feature extraction 2.19 h. Heads 7 × ~85 min, partly overlapped. Wall clock 10.3 h, final evaluation included. |
| Compute cost | ≈ 94 Colab compute units (152.90 → 58.52) |
| Epochs completed | encoder_full 10/12 (early stop, best epoch 5). fold0 and fold1 9/12 (best epoch 4). Every head ran 15,000 iterations. |
| Best validation AUC | Selected TIME-VAD head (A_code): **0.6897**. Encoder alone: 0.8564. Largest-K ablation: 0.7610. All on all frames, correct GT. |
| **Final test AUC (selected TIME-VAD head, A_code)** | **0.6828** (all frames) / 0.6326 (t ≥ 15) |
| **Final test AUC (best system: encoder alone, 10-crop)** | **0.8506** (all frames) / **0.8307** (t ≥ 15) |
| Final test AP | A_code 0.4574. Encoder alone 0.7768. |
| Official `evaluate_dota.py` on the selected head | 0.5059 (run with the official code) |
| Peak VRAM | 27.2 GiB (encoder training, bf16, batch 128) |
| Throughput | 463.6 training clips/s (encoder). 142 windows/s × 10 crops during extraction. |
| Best checkpoints | `encoder_full/checkpoints/best.pth`, `heads/A_code/best.pth`, `heads/A_code_largestK/best.pth` |

**Primary protocol.** Frame-level AUC with TIME-VAD's own test GT (`start ≤ t ≤ end`, verified frame-exact against `test_labels.npy`), with **each video scored against its own labels**.
- The official evaluation script scores almost every video against the first test video's labels. Section 6 covers this.
- Its number is reported alongside, as the user asked.
- Thresholds for precision, recall and F1 are chosen on validation and applied to test unchanged.

## 2. All variants (test set)

Source: `final/reports/final_metrics.json`. Predictions: `final/predictions/*.csv.gz`.

**Test AUC by variant**

| Variant | Val AUC (all frames) | Test AUC (all frames) | Test AP | Test F1 | Test AUC (t ≥ 15) | Official-eval logic |
|---|---|---|---|---|---|---|
| Encoder alone, encoder_full, 10-crop | 0.8564 | **0.8506** | 0.7768 | 0.6925 | 0.8307 | 0.4486 |
| Encoder alone, fold0 + fold1 mean | 0.8415 | 0.8288 | 0.7406 | 0.6664 | 0.8096 | 0.4926 |
| **Ablation: head with largest-K** (paper Table III "max") | 0.7610 | **0.7560** | 0.6844 | 0.5792 | 0.7246 | 0.2489 * |
| Head least-K, code preset (A_code) — **selected** | 0.6897 | 0.6828 | 0.4574 | 0.6117 | 0.6326 | 0.5059 * |
| Head least-K, paper preset (A_paper) | 0.6774 | 0.6777 | 0.4392 | 0.6096 | 0.6270 | 0.5728 * |
| Head least-K, cross-fit B_code (B0 + B1) | 0.6219 | 0.6134 | 0.4031 | 0.5718 | 0.5530 | 0.5438 |
| Head least-K, cross-fit B_paper | 0.6099 | 0.6058 | 0.3856 | 0.5855 | 0.5461 | 0.6331 |

\* The official `evaluate_dota.py` was run for every single-model variant. Its results match our line-by-line replay to within 1e-5: 0.505852 vs 0.505849, 0.572796 vs 0.572788, 0.248865 vs 0.248885. The B variants are ensembles, so they have the replay number only.

**Selection rule.** Maximum validation AUC among the TIME-VAD-head variants: the TIME-VAD method was the target.
- Encoder-only and ablation variants were evaluated but could never be selected (`selection.json`).
- `test_predictions_made_before_selection: false`.

![test AUC](plots/test_auc_by_variant.png)

### 2.1 Like-for-like comparison with the earlier R(2+1)D-18 scratch baseline

| Model | 1 view, t ≥ 15 | 10-crop, t ≥ 15 | 10-crop, all frames (TIME-VAD GT) |
|---|---|---|---|
| R(2+1)D-18 baseline (`outputs/r2plus1d_scratch`, 30 epochs) | 0.8179 | not run | — (1 view, all frames: 0.8385) |
| encoder_full (this run, 10 epochs) | 0.8165 | 0.8307 | 0.8506 |

Both are the same network family trained the same way, so it is no surprise they score the same with one view.
- The 1.4-point gain at t ≥ 15 comes from 10-crop test-time averaging. TIME-VAD's own CLIP features also use 10 crops.
- A further 2 points come from counting the first 15 frames of each video. These are almost always normal and easy.
- The encoder therefore does **not** improve on the baseline. It is the necessary replacement for CLIP.

## 3. What was replaced, and why

The full design rationale is in `reports/paper_analysis.md`.

| TIME-VAD component | Pretrained? | Replacement | Code |
|---|---|---|---|
| CLIP ViT-L/14-336 frame features, 10-crop, 768-d | yes | R(2+1)D-18 + 768-d ReLU embedding (dropout 0.2), trained from scratch on DoTA frame labels; 10-crop features (4 corners + center of 128→112, plus flips), 8-frame causal windows | `src/model.py`, `src/timevad/extract.py` |
| CLIP text anchors (27 positive / 19 negative) | yes | k-means centroids of accident / normal training features, same counts | `src/timevad/head.py` |
| CCD + DAD normal videos as negative bags | no (data) | Not used: neither dataset was available. Negative bags are DoTA pre-accident segments. | `src/timevad/head.py` |
| DTCA head, MLP, `TimeVADLoss`, least-K selection, sparsity and smoothness, sliding-window inference, `evaluate_dota.py` | no | **Unchanged official code** (`third_party/TIME-VAD` @ `4300de9`) | `src/timevad/train_head.py`, `final_eval.py` |
| Checkpoint selection on the test set (`main.py`, every 5 iterations) | — | Selection on validation only | `train_head.py` |

**Head presets.**
- `code`: the official repo defaults. lr 5e-4, wd 5e-3, margin 110.
- `paper`: the paper's text. lr 1e-4, wd 5e-4, margin 100.
- Both use batch 32, K = 4, T = 50, alpha 1e-4, temperature 0.1, sparsity 8e-3, smoothness 8e-4, 15,000 iterations, validation every 500 iterations.

**Cross-fitting (B).**
- A head trained on features from an encoder that saw the same videos gets near-perfect, overconfident training features.
- B0 and B1 test this: each head trains on features from the encoder that did **not** see its training videos (2 source-grouped folds), and the two are ensembled.
- Result: B was worse than A (0.61 vs 0.68), so this explanation does not account for the head's weakness.

## 4. Learning curves and convergence

### 4.1 Encoders

Per-epoch logs and plots are in `encoder_*/logs/epoch_metrics.csv` and `encoder_*/plots/`: train and val loss, val AUC, LR, throughput, GPU memory, and final ROC, PR and confusion matrix.

**Encoder val AUC by epoch (t ≥ 15)**

| Epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| encoder_full | .770 | .797 | .818 | .818 | .822 | **.831** | .826 | .826 | .830 | .822 |
| encoder_fold0 | .738 | .785 | .797 | .798 | **.805** | .793 | .803 | .798 | .799 | — |
| encoder_fold1 | .757 | .766 | .797 | .793 | **.803** | .792 | .803 | .794 | .795 | — |

- Validation AUC plateaus by epoch 4–5.
- Validation loss rises afterwards: encoder_full went from 0.47 to 0.57 while training loss kept falling. This is overfitting.
- Early stopping (patience 4) ended each run.
- This matches the 30-epoch baseline, whose best epoch was 4. Training longer does not help this architecture and data size.

### 4.2 TIME-VAD heads

Logs per head: `heads/<name>/logs/train_steps.csv` (every 50 iterations) and `eval_metrics.csv` (every 500).
- Each validation row records val AUC and AP, the **TIME-VAD objective computed on validation bags**, and per-frame BCE.

![heads val auc](plots/heads_val_auc.png)
![heads val loss](plots/heads_val_loss.png)
![heads train loss](plots/heads_train_loss.png)
![crossfit heads](plots/crossfit_heads_val_auc.png)

**Observations.**
- **Least-K, code preset (A_code):**
  - Peaks early: 0.690 at iteration 1,000.
  - Then drifts down to 0.51–0.60 while the validation objective rises from 16 to about 20.
  - Training loss keeps falling, so this is overfitting to the training bags.
- **Least-K, paper preset (A_paper):**
  - Lower learning rate, so steadier: 0.63–0.68 throughout.
  - Never gets above that band.
- **Largest-K ablation:**
  - Higher on average, and with a validation objective 2–3× lower (about 5.5 vs 16–20).
  - But very volatile: 0.56–0.76 between consecutive evaluations.
  - Its best checkpoint (0.761 at iteration 2,500) held up on test (0.756), so the gain is not a validation artifact. A single-point peak should still be read with that volatility in mind.
- **Cross-fitted heads:**
  - B0_code and B1_code fall **below 0.5** late in training: 0.436 and 0.477.
  - Under least-K the head can learn the inverted ordering.
- **No head reaches the encoder's own score (0.856 val).**
  - The head is trained with video-level labels only, so it cannot recover the frame-level information that the encoder was already trained on.
  - Training the heads longer would not have helped. Every least-K curve is flat or falling after its first 1,000–8,500 iterations.

## 5. The paper's key claim (Table III), tested from scratch

The paper attributes its entire 30-point DoTA gain to the magnitude reversal:

| | Max / largest-K | Min / least-K |
|---|---|---|
| Paper, DoTA | 64.26 | 94.44 |
| Paper, DAD | 75.36 | 84.43 |
| Paper, CCD | 95.50 | 95.38 |
| **This run, DoTA, correct GT** (same features, preset and iterations) | **0.7560** | 0.6828 |
| This run, DoTA, official `evaluate_dota.py` | 0.2489 | 0.5059 |

- The reason the paper gives is a CLIP-specific property: normal text anchors have larger mean magnitude (17.93) than accident anchors (15.38).
- Features learned from scratch have no such property: the accident class is the one the encoder is trained to respond to.
- So on our features the ordering is **reversed**: largest-K beats least-K by 7.3 points on test, consistent with validation.
- The official evaluation code ranks the two heads in the **opposite** order to the correct protocol, so its number does not measure detection quality.

## 6. Why the paper's 94.44 is not comparable

Details and reproductions are in `reports/paper_analysis.md`, `reports/eval_replay_output.txt` and `reports/gt_check_output.txt`.

1. **GT indexing bug in `evaluate_dota.py`.**
   - For 1,386 of the 1,402 test videos, the variable `k` is reset inside the window loop.
   - Each of those videos is therefore scored against the start of the first video's labels.
   - Our replay matches the official code to 1e-5 on every variant (Section 2).
2. **A content-free positional predictor scores 0.948 under the official script and 0.448 with the correct GT.** It outputs only a function of the frame index.
   - The quick run of this pipeline shows the same effect: the head on near-random features scored 0.8246 official and 0.4734 correct (`outputs/time_vad_scratch_quick/final.console.log`).
3. **Checkpoint selection on the test set.** `main.py` evaluates `DOTA_val.list` (the test videos) every 5 iterations and keeps the maximum.
4. **No DoTA checkpoint or DoTA features are released.** Only CCD result files are provided, so the 94.44 cannot be checked directly. Doing so would need CLIP extraction plus the CCD and DAD normal videos.

## 7. Deviations, failures and how they were handled

All failed attempts are kept on disk.

| Item | What happened | Handling |
|---|---|---|
| CCD and DAD normal videos | Not available | Negative bags are DoTA pre-accident segments (2,893 bags vs the paper's 4,130 CCD + DAD videos) |
| Validation selection | The official code selects on test | Validation only, by design |
| Head attempt 1 (A_code, A_paper) | Crashed at iteration 500 with a CPU/CUDA device mismatch in the new validation-loss logging. The CPU smoke test had not caught it. | Fixed in commit `87315d5` and relaunched. Failed directories: `heads/_failed_attempt1/{A_code,A_paper}`. `pipeline_timing.csv` records `rc=1`. |
| Largest-K ablation, first launch | Out of memory: feature extraction held 36.8 of 40 GB | Deferred until no encoder was running. `heads/_failed_attempt1/A_code_largestK_oom` |
| Largest-K ablation | Added after the plan was approved, at the user's request (paper Table III) | Evaluated on validation and test. Excluded from selection. |
| Training budget | The 24 h limit was dropped at the user's request | Early stopping ended every encoder well before the limit |
| Normalization | Kinetics mean and std used as constants | No pretrained statistics or weights are involved |

## 8. Files

- **Encoders** (`encoder_{full,fold0,fold1}/`):
  - `checkpoints/{best,last}.pth`, `config.yaml`, `environment.json`;
  - `logs/{epoch_metrics,train_steps,gpu_metrics}.csv`, `logs/training.log`;
  - `plots/` (the 9 plots TASK.md §7.4 requires);
  - `predictions/{validation,test}/*.csv.gz` (one view);
  - `reports/{experiment_summary,final_metrics_best}.json`.
- **Heads** (`heads/<name>/`): `best.pth`, `last.pth`, `run_info.json`, `logs/`, anchors, `console.log`.
- **Final evaluation** (`final/`):
  - `reports/{selection,final_metrics}.json`;
  - `predictions/{validation,test}_<variant>.csv.gz` (`video_id`, `frame_id`, `timestamp`, `ground_truth`, `anomaly_score`);
  - `official_eval_curves/` (output of the official code);
  - `plots/` (ROC, PR, confusion for the selected head).
- **Run logs:**
  - `../timevad_pipeline_console.log` (whole run);
  - `*.console.log`, `extract_*.log`;
  - `pipeline_timing.csv`.
- **Quick end-to-end check:** `../time_vad_scratch_quick/` (80 train / 20 val videos).

## 9. Conclusion

1. The TIME-VAD architecture trained without any pretrained component reaches **0.683 test AUC** under the correct protocol with its own least-K design. It reaches **0.756** with the magnitude ordering reversed.
2. The best from-scratch system in this pipeline is the encoder alone: **0.8506** test AUC on all frames (0.8307 at t ≥ 15). At equal test-time settings it is no better than the earlier R(2+1)D-18 baseline.
3. The large DoTA number in the paper relies on the CLIP magnitude property and is inflated by the evaluation code. Neither carries over to features learned from scratch.
