# DoTA dataset — source & validation report (2026-11-20)

## Source actually used
- **Kaggle mirror `uom200399g/dota-dataset`** (third-party re-upload, updated 2024-12-19, license "other").
- Downloaded with `tools/download_dota.py` (Kaggle API, resumable): `data/DoTA/raw/dota-dataset.zip`,
  58,958,710,595 bytes (exactly the Kaggle-reported size), 50 min @ ~20 MB/s.
- Zip integrity: 508,379 members, **all CRC-32 valid** (`zipfile.testzip`).
- Why not official: all official Google Drive links return 404 and 0/184 YouTube source videos remain
  (see `dataset_blocker.md`).

## Reference used for comparison (official)
`github.com/MoonBlvd/Detection-of-Traffic-Anomaly/dataset/`: `DoTA_annotations.zip` (4,677 JSON),
`metadata_train.json` / `metadata_val.json`, `train_split.txt` (3,275) / `val_split.txt` (1,402).

## Results (`tools/validate_dota.py` → `dataset_manifest.json`, `dataset_manifest_videos.csv`)
| Check | Result |
|---|---|
| Official videos present | **4,677 / 4,677** (train 3,275, test 1,402) |
| Annotation JSONs byte-identical (SHA-256) to official | **4,677 / 4,677** |
| Videos whose frames 000000..num_frames-1 are all present | **4,677 / 4,677** (no missing frame anywhere) |
| Videos with exactly num_frames frames | 4,598 (all 1,402 test videos exact) |
| Videos with extra unannotated tail frames | 79 (all train), 3,037 frames total |
| Zero-byte / undecodable JPEGs | **0 / 503,702** (every frame fully decoded with PIL) |
| Resolution | 1280x720 for every frame |
| Extra clip folders not in official metadata | 203 (23,015 frames) |
| Split: train/test disjoint, equals metadata | yes / yes |

## Interpretation of the differences
- **203 extra clip folders**: all from DoTA YouTube sources (195 listed in DoTA_urls.txt), no annotations.
  The original Drive release is documented to contain extra folders: issue #22 reports 4,992 folders
  (~0.5M frames), issue #40 reports unannotated extra videos. The 109 "empty folders" in issue #36
  are **none** of the 4,677 official videos; zip/Kaggle cannot store empty folders, and
  4,992 − ~112 empty ≈ 4,880 folders here. → consistent with the original release.
- **79 videos with extra tail frames**: annotations (labels list) stop at num_frames; frames beyond are
  unlabeled. Same FFmpeg encoder signature as the labeled frames.
- **Encoder forensics**: every sampled frame (300 random official videos, 203 extra folders, all 79
  tail frames) carries JPEG comment `Lavc57.107.100` (FFmpeg 3.4, ~2018) → single original extraction,
  no sign of re-extraction or patching from another source.
- **Official metadata bug**: `gXezhrOijmQ_004598` has `num_frames=114` but
  `video_end-video_start+1 = 119`, `len(labels)=119`, `anomaly_end=119`. The mirror has 119 frames,
  i.e. frames agree with labels/annotation bounds; the metadata `num_frames` field is the typo.

## Limits
DoTA publishes no per-frame or archive checksums, so **pixel-level identity with the authors' Drive
archive cannot be proven**. Everything that can be checked against official artifacts matches.

## Protocol decisions for training/evaluation
- Use only the 4,677 official videos and official split; ignore the 203 unannotated folders.
- Use frames 0..num_frames-1 per video (labels from official annotations); ignore tail frames.
  Exception: `gXezhrOijmQ_004598` uses len(labels)=119.
- Index convention, verified against per-frame `labels[].accident_id` (accident_id != 0 = anomalous):
  for 4,667 / 4,677 videos the positive frames are exactly `anomaly_start <= t < anomaly_end`
  (end exclusive, 0-based). 10 videos deviate (4 with gaps inside the interval, 2 with end inclusive,
  4 with labels extending/stopping a few frames off). Which source (metadata interval vs per-frame
  labels) is used for ground truth will be fixed to match the Simple-TAD evaluation reference
  before training and documented in the final report.
