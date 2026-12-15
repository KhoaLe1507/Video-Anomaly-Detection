# Do DoTA methods use future frames when scoring frame t? (code audit, 2026-12-15)

**Method.** Each repo was shallow-cloned into `third_party/ext_*`. That folder is gitignored and the code was read only, never run. Line references are given at the commits below.

| Method (DoTA AUC as reported) | Repo @ commit | How the score for frame t is produced | Uses frames after t? |
|---|---|---|---|
| **TIME-VAD** (94.44) | sumitmishra209/TIME-VAD @ 4300de9 | Sliding 50-frame windows (`evaluate_dota.py` L133–150). See below. | **Yes, partly** |
| **Simple-TAD** (R(2+1)D 81.5; DAPT-VideoMAE 86.4–88.4) | tue-mps/simple-tad @ dce2c50 | Window of the last τ frames; label and score are taken at `seq[-1]` (`dota.py` L209–219, `dataset/sequencing.py`). The paper (Sec. 3.1) defines X_t = {I_{t−τ+1} … I_t}, with τ = 16 at 10 FPS. | **No**: causal. Frames t < τ−1 are not scored. |
| **MOVAD** (82.2) | IMPLabUniPr/movad @ 3accf70 | Online loop over frames (`src/test.py` L58–75). Input `x = video[:, :, i−NF:i]` (NF = 4 in the best config v4_2), so frame i itself is excluded. An LSTM state carries long-term memory across the whole video. | **No**: strictly past, with a one-frame lag. Has long-term memory. |
| **ResNet+NST** (74.0) | DeSinister/CycleCrash @ 491c895 (`src/vidnext/rensetplusNST.py`) | An ablation of VidNeXt [CycleCrash, WACV 2025]. The repo contains no DoTA code. Simple-TAD's Table 2 marks only TTHF, PromptTAD and ISCRTAD as "from prior work", so ResNet+NST was presumably run by Simple-TAD with its own causal loader. In CycleCrash itself, clips cover [t, t+1 s] and are labelled at t+1 s+`future_sight` (`data_loader.py` L127–137), i.e. anticipation. | **No** (inferred, not verified on DoTA) |
| **ConvAE** (64.3, reported by TTHF and others) | MoonBlvd/Detection-of-Traffic-Anomaly @ f8f603b (`ConvAE/`) | Test video split into **non-overlapping 10-frame blocks** `[t, t+10)`, each reconstructed as a whole (`a3d.py` L87–93), so the first frame of a block sees 9 future frames. Then **per-video min–max normalization** over the whole video's scores (`train.py` L137–142; `test.py::get_score_label`, `normalize=True`). | **Yes**: up to 0.9 s ahead, plus whole-video normalization. |
| This work (encoder alone) | — | 8 past frames [t−7 … t] | **No** |

## Details

**TIME-VAD.**
- The DTCA block is bidirectional by design:
  - dilated Conv1d with symmetric padding (`model.py` L110–125);
  - unmasked non-local attention over all 50 positions (L27–100);
  - a learned positional encoding of length 50.
- In training, the whole video is resampled to 50 segments.
- In DoTA evaluation:
  - frames 0–48 of each video take their scores from the first window [0, 49];
  - videos shorter than 50 frames (16 test videos) are resampled whole.
- Result: 48.1% of all test frames and 38.3% of accident frames are scored with future context.
- The labelled accident start falls inside frames 0–48 in 80.9% of test videos. So the start boundary is scored while the model can already see the collision.

**Simple-TAD extra (relevant to fixing F1).**
- `dataset/data_utils.py` contains `compute_time_vector` (time to and from the anomaly) and `smooth_labels`: sigmoid ramps over 2 s before and 1 s after the anomaly.
- These are used when `--loss 2bce` is selected (`dota.py` L112–113).
- The released fine-tuning jobs (`jobs/`) all use `--loss crossentropy`.
- So soft boundary labels already exist as an option in prior code. A boundary-aware target alone would not be novel.

**MOVAD extra.**
- It already pairs a short-term clip model (Video Swin, Kinetics-pretrained) with a causal long-term memory (LSTM).
- Its README ablation: short-term alone 74.46, plus long-term memory 79.21.
- So causal memory over the video is also prior art. It is pretrained and runs at 640×480.

**GT conventions differ slightly.**

| Method | Positive frames |
|---|---|
| MOVAD (`gt_cls_target`), ConvAE (`labels[start:end] = 1`) | `start ≤ t < end` |
| TIME-VAD | `start ≤ t ≤ end` |
| Simple-TAD | per-frame `accident_id`, which equals `start ≤ t < end` for 1,309 of 1,402 test videos |
