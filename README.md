# Rethinking the Necessity of Pretraining for Online Traffic Accident Detection

*Working title. Draft README of the paper. Dataset download, validation and cache: [docs/SETUP.md](docs/SETUP.md); numbers are the measured ones in `outputs/`, and anything not yet measured is marked as such.*

**Question.** Recent traffic accident detectors (e.g. Simple-TAD, 2025) reach 86-88 frame AUC on DoTA by fine-tuning video
transformers pretrained on Kinetics-400 or on large driving corpora (VideoMAE, DAPT). Is that pretraining necessary?

**Answer, so far.** No, not to reach that level. A causal Conv-Swin of 14.6M parameters, **randomly initialized and trained in one
stage** on DoTA (plus the public CAP-DATA driving videos), detects accidents online at **87.13 AUC on DoTA test** and **84.47 AUC on
DADA-2000 zero-shot**. Simple-TAD reports 86.4 / 84.3 for its smallest model with driving-domain pretraining (DAPT-S) and 83.7 / 83.7
for VideoMAE-S pretrained on Kinetics-400. Simple-TAD uses 224 px input; we use 112 px.

![architecture](docs/figures/architecture_v2.png)

*Figure: the earlier MOVAD-scratch models with memory (`2_lstm_v2`, `2_slots_v2`): a 4-frame Conv-Swin encoder and an LSTM or SG-SlotSSM memory on its stage-3 and stage-4 tokens (contribution 3). A figure of the 16-frame Conv-Swin and its heads is still to be drawn.*

## Main contributions

1. **A from-scratch video transformer for online accident detection that matches pretrained models.**
   A Conv-Swin encoder (two convolutional stages, two Video-Swin stages with time-causal attention) reads a 16-frame window at 10 FPS
   and emits 8 online scores: score *k* sees frames 0..2k+1 only, so every output is a causal prediction and is trained on its own label.
   No weights, features or detectors from any third party are used, at training or at test time.

2. **A one-stage training recipe that replaces pretraining by dense supervision of the same data.** Beside the per-frame accident label,
   the network is trained, in the same run, to
   - rank accident frames above normal frames of the same video (rank loss);
   - point at the accident on a 14x14 map, learned from DoTA's boxes and used to pool the features it decides from: no boxes and no
     detector are needed at test time ("place" head);
   - tell whether the ego vehicle is involved (ego head);
   - reconstruct masked 16x16 patches (a masked-autoencoding loss inside the supervised run, not a separate pretraining stage).

   Strong augmentation (crop, flip, color, blur, erasing, speed change), EMA, 80 epochs, model selection on validation only.

3. **Evidence that long-term memory is not where the gain is.** We add memories used by recent online methods (LSTM as in MOVAD,
   SG-SlotSSM as in VAD-JEPA) on top of the encoders:
   - with a short 4-frame encoder (MOVAD-like), memory adds +1.97 AUC / +1.29 position-matched AUC on DoTA test, and almost nothing
     on DADA (+0.24 / +0.13);
   - with the 16-frame Conv-Swin it adds nothing on validation, DoTA test or DADA, for both encoders (6 measurements, all within
     ±0.2 AUC), and once it hurts (DADA, DoTA-only encoder: -1.4 AUC).

   Most of the AUC that memory adds to short-window models comes from knowing *when* in the clip a frame is, not *what* happens:
   the position-matched AUC, which is blind to that cue, rises by much less.

4. **A stricter evaluation protocol.** All scores are online (causal) and unsmoothed, "unknown" videos are kept, and AUCs are compared
   only at the same first scored frame (t >= 4 as MOVAD, t >= 15 as Simple-TAD). We also report the **position-matched AUC**
   (`pm_auc`): only pairs of frames with the same index in their videos are compared, so a model that only counts frames scores
   exactly 0.5. On DoTA a frame-index-only predictor already reaches about 0.75-0.78 AUC, and 0.55 on DADA-2000, so plain AUC can
   reward this shortcut.

5. **An architecture-controlled comparison with a CNN** *(in progress)*. R(2+1)D-18, trained with exactly the same data, heads,
   losses, augmentation and schedule (only the trunk is swapped, made causal in time), isolates the effect of the transformer from
   the effect of the recipe.

## Results

Frame-level ROC AUC (%), online, no smoothing. DoTA: 1,402 test videos. DADA-2000: 1,023 test videos, frames >= 45, zero-shot
(trained on DoTA only, never on DADA); **duplicates between DADA-2000 and DoTA have not been checked**.

### DoTA test

| Model | Pretraining | Input | Params | AUC t>=4 | pm_auc | AUC t>=15 |
|---|---|---|---|---|---|---|
| MOVAD (paper) | Something-Something v2 | 640x480 | - | 82.17 | - | - |
| Simple-TAD, R(2+1)D (paper) | see paper | 224 | - | - | - | 81.5 |
| Simple-TAD, VideoMAE-S (paper) | Kinetics-400 | 224 | - | - | - | 83.7 |
| Simple-TAD, DAPT-S (paper) | driving-domain (DAPT) | 224 | - | - | - | 86.4 |
| Simple-TAD, DAPT-B / L (paper) | driving-domain (DAPT) | 224 | - | - | - | 87.9 / 88.4 |
| R(2+1)D-18, own earlier recipe | none | 112 | 31.3M | 82.91 | 79.00 | 81.79 |
| MOVAD-scratch (`2_lstm_16`) | none | 112 | 14.3M | 81.61 | 77.81 | 80.77 |
| **Conv-Swin, DoTA only** (run B) | none | 112 | 14.6M | 85.96 | 83.11 | 85.11 |
| **Conv-Swin, DoTA + CAP** (run A) | none | 112 | 14.6M | **87.13** | **84.14** | **86.29** |

### DADA-2000, zero-shot

| Model | Pretraining | AUC | pm_auc | ego | non-ego |
|---|---|---|---|---|---|
| Simple-TAD, MOVAD (paper) | SSv2 | 75.2 | - | - | - |
| Simple-TAD, R(2+1)D (paper) | see paper | 78.4 | - | - | - |
| Simple-TAD, VideoMAE-S (paper) | Kinetics-400 | 83.7 | - | - | - |
| Simple-TAD, DAPT-S (paper) | driving-domain (DAPT) | 84.3 | - | 91.2 | 78.7 |
| Frame index only | - | 55.42 | 50.0 | - | - |
| R(2+1)D-18, own earlier recipe | none | 79.29 | 76.24 | - | - |
| MOVAD-scratch (`2_lstm_16`) | none | 76.89 | 73.82 | - | - |
| **Conv-Swin, DoTA only** (run B) | none | 83.13 | 79.97 | 90.11 | 77.44 |
| **Conv-Swin, DoTA + CAP** (run A) | none | **84.47** | **81.17** | 90.43 | 79.74 |

### Memory on top of the encoder

| Encoder | Memory | Val AUC / pm_auc | DoTA test AUC / pm_auc | DADA AUC / pm_auc |
|---|---|---|---|---|
| 4-frame Conv-Swin | none | 80.91 / 78.27 | 79.64 / 76.52 | 76.65 / 73.69 |
| 4-frame Conv-Swin | LSTM (`2_lstm_16`) | 82.44 / 78.95 | 81.61 / 77.81 | 76.89 / 73.82 |
| Conv-Swin, run A | none | 88.20 / 85.70 | 87.13 / 84.14 | 84.47 / 81.17 |
| Conv-Swin, run A | SG-SlotSSM | 88.09 / 85.81 | 87.05 / 84.21 | 84.46 / 81.36 |
| Conv-Swin, run B | none | 86.91 / 84.34 | 85.96 / 83.11 | 83.13 / 79.97 |
| Conv-Swin, run B | SG-SlotSSM | 86.96 / 84.40 | 86.07 / 83.19 | 81.74 / 79.85 |

The memory is chosen on validation `pm_auc` (frozen encoder, memory trained on its features; a joint and a two-stage variant were
worse on validation). It sees the last 64 frames (6.4 s) and restarts at every clip, so it cannot learn the position in the video.

## Caveats

- **Comparison with Simple-TAD is across papers.** Their input is 224 px; their paper does not state whether scores are online or
  smoothed, nor which DADA-2000 split is used. Our numbers come from one training seed each.
- **Duplicates between DADA-2000 and DoTA were not checked.** DADA numbers are reported as zero-shot under that caveat.
- **CAP-DATA** was added for run A only; run B (DoTA only) is the like-for-like comparison with DoTA-only models.
- The individual effect of each auxiliary loss has **not** been ablated yet; contribution 2 describes the recipe, not a per-loss gain.
- The CNN of contribution 5 is still training; until it finishes, the gap to R(2+1)D-18 mixes architecture and recipe.

## Reproducing

```bash
python -m oneshot.train --config oneshot/configs/dota_cap.yaml          # run A (DoTA + CAP)
python -m oneshot.train --config oneshot/configs/dota.yaml              # run B (DoTA only)
python -m oneshot.train --config oneshot/configs/dota_cap.yaml --eval test
python -m oneshot.eval_dada --run outputs/oneshot/dota_cap              # DADA-2000, zero-shot
python -m oneshot.mem_train extract --config oneshot/configs/mem_base.yaml   # memory on run A: features, then
python -m oneshot.mem_train stage1  --config oneshot/configs/mem_s1.yaml     # SG-SlotSSM on the frozen encoder
python -m oneshot.eval_mem --run outputs/oneshot/mem/s1_small_L64 --split test|dada
python -m oneshot.train --config oneshot/configs/r2p1d_cap.yaml         # R(2+1)D-18 with run A's recipe
```
