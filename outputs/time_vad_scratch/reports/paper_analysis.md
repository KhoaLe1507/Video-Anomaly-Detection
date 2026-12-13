# TIME-VAD (Mishra et al., IEEE T-ITS 2025): what drives the reported DoTA AUC of 94.44

Analysis done 2026-12-13, before any training. No GPU used.
Sources: the paper (`R2_Time_VAD.pdf`) and the official code, https://github.com/sumitmishra209/TIME-VAD at commit
`4300de98055c80fc646b334d5123dbb56a174fb4`.

## 1. What the paper says the method is
- Frozen CLIP ViT-L/14-336 frame features (768-d, 10-crop). These are pre-computed, so the backbone is frozen.
- 19 negative and 27 positive text anchors, embedded with the CLIP text encoder (`data/clip_features{1,2}.npy`).
- A trainable DTCA temporal block (dilated Conv1D pyramid plus 3 non-local attention blocks with a learned
  positional encoding of length 50), then a 3-layer MLP head (512-128-1).
- Weak supervision (video labels only):
  - "least-K" magnitude MIL loss.
  - BCE on the least-K scores.
  - Text-anchor contrastive loss.
  - Sparsity and smoothness regularizers.
- DoTA training data:
  - Positive bags: 3,275 DoTA train videos.
  - Negative bags: 4,130 normal videos taken from **CCD and DAD**.
  - Videos are resampled to 50 segments.
- DoTA test: 1,402 test videos (`val_split.txt`), 142,747 frames, sliding 50-frame windows.
- The paper attributes the jump from 64.26 to 94.44 (Table III) to reversing the magnitude assumption ("least-K").

## 2. What the official code actually does on DoTA
1. **Checkpoint selection on the test set.**
   - `main.py` evaluates `DOTA_val.list` (the 1,402 test videos) every 5 iterations (`eval_freq=5`, `max_epoch=15000`).
   - It keeps the checkpoint with the best test AUC.
   - That is up to about 3,000 test evaluations to pick a maximum from.
2. **Ground-truth indexing bug in `evaluate_dota.py::test`.**
   - The variable `k` is both the offset into `test_labels.npy` and the "first window" flag of the sliding-window loop.
   - For every video with at least 50 frames, the loop sets `k = 0` and then `k = 1`.
   - From the second such video on, each video is therefore scored against `gt[1 : 1 + n]`. This is the start of the
     **first test video's** labels (followed by the second video's labels), not its own labels.
   - 1,386 of the 1,402 test videos have at least 50 frames.
   - The effective label for almost every video is the same fixed pattern:
     `000` followed by 45 × `1` (frames 3–47), then `0`, and so on.
3. **The predictions depend on window position.**
   - The non-local blocks add a learned positional encoding (`seq_len=50`).
   - In the sliding-window evaluation, frames 0–49 get the scores of window positions 0–49 of the first window.
   - Every later frame gets the score of the last position of its own window.
   - The model can therefore produce a fixed score profile over frame index, independent of the video content.

## 3. Numerical check (`tools/timevad_eval_replay.py`, output in `eval_replay_output.txt`)
The script replays the exact GT-indexing logic of `evaluate_dota.py` on per-frame scores.
`test_labels.npy` equals the per-video `anomaly_start <= t <= anomaly_end` labels concatenated in `DOTA_val.list` order:
- Total length: 142,747 frames.
- Differences from our `accident_id > 0` labels: about 1 frame per video, because of the inclusive end (`timevad_gt_check.py`).

So the replay uses the authors' own label file.

| Predictor | Uses the video? | Official TIME-VAD eval AUC | Correct per-video GT AUC |
|---|---|---|---|
| R(2+1)D-18 from scratch (our TASK.md model) | yes | 0.4536 | 0.8385 |
| Window-position profile: frames 3–47 high, others low | **no** | **0.9478** | 0.4478 |
| Same profile, frames ≥ 50 at 0.5 | **no** | 0.9521 | 0.4535 |
| Position lookup `gt[1+t]` | **no** | 0.9938 | n/a |
| 0.6 × position profile + 0.4 × R(2+1)D | partly | 0.9400 | 0.6180 |

## 4. Conclusion
- On DoTA, the 94.44 figure is reproduced, within one AUC point, by a score profile that ignores the video entirely.
- The official evaluation rewards that profile because of the GT-indexing bug.
- The architecture can produce such a profile through its positional encoding.
- Test-set checkpoint selection over thousands of evaluations will find a checkpoint close to it.
- Under correct labels, that kind of model scores at or below chance, while a real detector scores 0.84 but **0.45**
  under the official eval.
- **The 94.44 AUC is therefore not a measure of accident detection quality**, and no from-scratch model can "approach"
  it by being a better detector.
- The parts of TIME-VAD that are real and transferable are:
  - The temporal head (DTCA) over per-frame features.
  - The paired normal/accident bag training.
  - The use of a strong, frozen, semantically aligned frame encoder (CLIP).
- What we can reproduce from scratch is the method under a correct protocol, with an honest number to report.

Caveats:
- We cannot run the authors' checkpoint: the DoTA checkpoint and the CLIP features are not released.
- The positional explanation is therefore shown to be *sufficient*, not proven to be what their checkpoint does.
- The indexing bug and the test-set selection are facts of the released code.
