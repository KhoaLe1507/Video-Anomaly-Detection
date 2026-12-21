# Failure analysis — where the missing 15% AUC comes from

**Model:** encoder alone, encoder_full, 10-crop. This is the best from-scratch system: test AUC 0.8506 on all frames with the correct per-video GT.

**Data:** 1,402 test videos, 142,747 frames.
- Predictions: `final/predictions/test_encoder_only_full.csv.gz`.
- Video attributes: the official DoTA annotations.
- Run on CPU with no model and no GPU.

**Reproduce:**

```
python tools/failure_analysis.py --pred outputs/time_vad_scratch/final/predictions/test_encoder_only_full.csv.gz --out outputs/time_vad_scratch/reports/failure_analysis
```

Raw outputs are in `failure_analysis/`: `failure_analysis.json`, `auc_loss_by_region_pair.csv`, `per_video.csv`, and the aligned score curves.

**How the AUC loss is counted.**
- Frame AUC is the fraction of (accident frame, normal frame) pairs that the model orders correctly.
- AUC loss is the fraction of pairs it orders wrongly: 1 − 0.8506 = 0.149.
- Every wrongly ordered pair is attributed to the time region of both of its frames.

## F1 — Temporal boundaries: about 65% of the loss

**Share of all wrongly ordered pairs** (rows: the accident frame; columns: the normal frame it loses to):

| Accident frame \ normal frame | > 2 s before start | 0–2 s before start | 0–2 s after end | > 2 s after end | Row total |
|---|---|---|---|---|---|
| First 1 s of the accident | 5.7% | 10.7% | 9.9% | 5.5% | 31.8% |
| Rest of the accident | 12.1% | 23.0% | 21.4% | 11.5% | 68.0% |
| **Column total** | 17.8% | **33.7%** | **31.4%** | 17.0% | 100% |

**Mean score by region**

| Region | Frames | Mean score |
|---|---|---|
| > 2 s before | 25,013 | 0.220 |
| 0–2 s before | 26,940 | 0.349 |
| First 1 s of accident | 13,983 | 0.672 |
| Rest of accident | 34,687 | 0.704 |
| 0–2 s after end | 23,310 | 0.369 |
| > 2 s after end | 18,814 | 0.281 |

**Score by decile of the labelled accident interval**

| Decile | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th | 9th | 10th |
|---|---|---|---|---|---|---|---|---|---|---|
| Mean score | .567 | .692 | .746 | .766 | .768 | .766 | .741 | .706 | .640 | .553 |

![aligned](failure_analysis/score_aligned_boundaries.png)

**The model does not switch on and off at the labelled boundaries. Its score rises and falls smoothly around them:**
- It starts rising about 1 s **before** `anomaly_start`. It crosses 0.5 before the start in 67% of videos (median −0.5 s).
- It reaches its maximum about 1 s after the start.
- It starts falling about 1 s before `anomaly_end`.

**Consequences:**
- 65% of all wrongly ordered pairs involve a normal frame **within 2 s** of the accident: the build-up or the aftermath.
- The first and last deciles of the accident interval score barely above those neighbouring normal frames.

**Causes.**

*Annotation side.* The DoTA paper defines the labels precisely: Yao et al., arXiv:2004.03044, Section 3, "Temporal Annotations".
- Start: "the time when the anomaly was inevitable."
- End: "the time when all anomalous objects are out of the field of view or are stationary."
- Each video was labelled by three annotators and the times were averaged.
- The authors state that "labeling traffic anomalies is subjective, especially for properties like start and end times". They report no agreement statistic.

So the pre-start frames are DoTA's deliberate *precursor* phase: dangerous but still avoidable. The last part of the window contains wrecked vehicles coming to rest.

This explains the shape of the score curve:
- The score starts rising during the precursor phase. It crosses 0.5 before the start in 67% of videos, so the model sees danger but cannot place the moment of inevitability.
- It peaks about 1 s after the start, plausibly at the visible impact, which follows the moment of inevitability.
- It decays during the "coming to rest" phase, which by definition is still labelled anomalous but has little motion.

Most of F1 is therefore a hard **semantic** distinction that the labels encode on purpose: precursor vs inevitable, and at rest after the crash vs normal. Only part of it is annotation noise; how much cannot be measured without agreement data.

*Model side (by construction):*
- Each score comes from an 8-frame, 0.8 s window. The network has no state, so it cannot know that an accident has already started and is still in progress.
- The class-weighted per-frame cross-entropy treats a frame 0.1 s from a boundary the same as one 5 s away.

**Diagnostic:**

| Frames removed from the AUC | AUC |
|---|---|
| None | 0.8506 |
| Normal frames within 0.5 s of the interval | 0.869 |
| Normal frames within 1 s | 0.879 |
| Normal frames within 2 s | 0.889 |
| ±1 s around both boundaries (accident and normal frames) | **0.899** |

This is a diagnostic only, not a reportable metric.

## F2 — Hard video types: small or distant actors, non-ego accidents, pedestrians

**AUC within each group** (the group's own frames only):

| Attribute | Hard group | Easy group | Gap |
|---|---|---|---|
| Ego vehicle involved | non-ego **0.800** (597 videos) | ego 0.886 (805) | 8.6 |
| Median size of the annotated anomalous object (tertiles) | small **0.797** (436) | large 0.890 (436) | 9.3 |
| Accident type | unknown 0.768 (33), pedestrian 0.798 (39) | turning 0.869 (485), oncoming 0.862 (134) | 7–10 |
| Video length (tertiles) | long 0.828 | short 0.866 | 3.8 |
| Accident duration (tertiles) | long 0.847 | short 0.878 | 3.1 |
| Lighting | night 0.839 (188) | day 0.853 (1,214) | 1.4 |

![groups](failure_analysis/auc_by_attribute.png)

**Interpretation.**
- The strongest factors are **object size** and **ego vs non-ego**. They are the same problem: in a non-ego accident the colliding vehicles are usually farther away and smaller.
- The input pipeline makes this worse:
  - each 1280×720 frame is squashed, without keeping the aspect ratio, to 128×128, then cropped to 112×112;
  - that is a 10× downscale horizontally and 6× vertically;
  - a car that is 5% of the frame wide ends up about 6 px wide.
- Ego accidents produce large whole-frame motion (shake, sudden stop) that is visible even at 112 px.
- Night costs little, so lighting is not the main issue.

## F3 — Calibration across videos: small

| | AUC |
|---|---|
| Ranking frames within each video (mean over videos) | 0.885 (median 0.932) |
| Pairs from the same video | 0.874 |
| Pairs from different videos | 0.851 |
| Per-video min–max normalization (non-causal diagnostic) | 0.856 |

- 61% of videos have within-video AUC above 0.9. Only 2.6% are below 0.5.
- Even an oracle per-video normalization gains only 0.5 points.
- So differences in scene baseline between videos are a minor factor.
- The loss comes from ordering frames near the boundaries (F1) and from weak responses in hard video types (F2).

## Summary: what limits 0.85

| Failure | Evidence | Rough size |
|---|---|---|
| F1: soft and late response at the temporal boundaries, from a short stateless window and hard frame labels | 65% of wrongly ordered pairs involve normal frames within 2 s of the accident. Removing ±1 s around the boundaries → 0.899. | ~5 points |
| F2: small or distant actors (non-ego, pedestrian), made worse by the 128 px squashed input | Small 0.797 vs large 0.890. Non-ego 0.800 vs ego 0.886. | Not measured overall: a 9-point gap inside a third of the videos |
| F3: calibration across videos | Oracle normalization +0.5 | < 1 point |
| Annotator disagreement at the boundaries (DoTA averages 3 annotators, no agreement statistic published) | Part of F1 | Not measurable from the data |

The sizes overlap and are not additive. They come from removing or grouping frames, not from retraining.

## Fixes that need no pretrained weights (each must be tested by training)

1. **Temporal context and state, for F1.**
   - Add a supervised temporal model over the per-frame encoder embeddings: a causal TCN or a small transformer over the last 5–10 s, trained on frame labels.
   - The 768-d features for every frame already exist in this pipeline (`extract.py`), so this costs little GPU time.
   - This is not TIME-VAD's weakly supervised MIL head: it uses the frame labels the encoder already has.
2. **Boundary-aware training targets, for F1.**
   - Soft or ramped labels within ±1 s of the start and end, or a loss that down-weights boundary frames.
   - Optionally, an auxiliary "time to start" or "time since start" regression, which gives the model a notion of event phase.
3. **Higher resolution that keeps the aspect ratio, for F2.**
   - For example 112×200 (16:9) instead of a squashed 112×112, or a second stream that sees a 2× zoomed crop of the road area.
   - A motion stream (frame differences) can make small moving actors stand out without any pretrained flow network.
4. **Self-supervised pretraining on DoTA's own frames** (MAE or contrastive). This is allowed under "no external pretrained weights" if it uses only the training videos, as TASK2 did.

**What would make this a paper contribution.**
- Show, with the same from-scratch backbone, that the fixes close the specific gaps identified here:
  - the boundary region (F1), measured with the tolerance diagnostic;
  - the small / non-ego groups (F2).
- Do this under the correct protocol, with ablations for each component.
- The analysis itself is a contribution: the boundary-loss decomposition, the attribute breakdown, and the evaluation-bug audit of TIME-VAD.

## Same analysis on the R(2+1)D-18 scratch baseline

**Baseline:** `outputs/r2plus1d_scratch`, 30 epochs, best epoch 4, one view.
- Predictions: `predictions/test/test_predictions_best.csv.gz`.
- Raw outputs: `outputs/r2plus1d_scratch/reports/failure_analysis/`.
- Scored here on all frames with the TIME-VAD GT, so its AUC is 0.8395. Its 0.8179 is on t ≥ 15 with the `accident_id > 0` GT.

**Overall**

| | Baseline, 1 view | Encoder, 10-crop |
|---|---|---|
| AUC, all frames | 0.8395 | 0.8506 |
| Share of loss: normal frames 0–2 s before / 0–2 s after | 33.9% / 31.0% | 33.7% / 31.4% |
| Share of loss: first 1 s of the accident / rest of the accident | 32.2% / 67.6% | 31.8% / 68.0% |
| AUC after removing ±1 s around both boundaries | 0.8895 | 0.8994 |
| Within-video AUC (mean / median) | 0.870 / 0.921 | 0.885 / 0.932 |
| Per-video min–max diagnostic | 0.845 (+0.6) | 0.856 (+0.5) |
| Fires before the start (score ≥ 0.5) | 65% of videos, median −0.6 s | 67%, −0.5 s |

**AUC by group**

| Group | Baseline | Encoder |
|---|---|---|
| small objects / large objects | 0.786 / 0.879 | 0.797 / 0.890 |
| non-ego / ego | 0.785 / 0.878 | 0.800 / 0.886 |
| night / day | 0.835 / 0.841 | 0.839 / 0.853 |
| long / short video | 0.814 / 0.856 | 0.828 / 0.866 |
| unknown / pedestrian / turning | 0.753 / 0.819 / 0.860 | 0.768 / 0.799 / 0.869 |

**Conclusion.**
- The failure profile is essentially identical across two independently trained from-scratch R(2+1)D-18 models.
- Both models show the same boundary share (about 65%), the same 9-point gap between small and large objects and between non-ego and ego, and the same minor calibration term.
- So F1 and F2 are **systematic** to from-scratch 3D-CNN accident detection at this input resolution, not artefacts of one run.
- 10-crop averaging lifts almost every group by about 1 point and changes no failure mode.
- The one group that dropped, pedestrian (0.819 → 0.799), has only 39 videos.
