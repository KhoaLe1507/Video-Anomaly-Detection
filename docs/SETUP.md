# R(2+1)D-18 on DoTA — trained 100% from scratch

Supervised, frame-level traffic-anomaly classification on the DoTA benchmark with torchvision
`r2plus1d_18(weights=None)` (random init, no pretrained weights or pretrained features anywhere).

> This is **supervised binary classification** (input frames [t-7..t] -> P(anomaly at t)), trained with
> DoTA's per-frame labels. It is *not* the unsupervised VAD protocol of the original DoTA paper, and it
> does not do spatial localization (no STAUC).

## Layout
```
configs/r2plus1d_scratch.yaml   experiment configuration
tools/download_dota.py          resumable dataset download (Kaggle mirror; official Drive is 404) + CRC + extract
tools/validate_dota.py          validation vs official annotations -> dataset_manifest.json
tools/build_cache.py            full-frame 128x128 uint8 cache per video (fast dataloading)
src/data.py                     DoTA window dataset, splits, sampler, GPU normalization/augmentation
src/model.py                    torchvision R(2+1)D-18, 2-class head
src/preflight.py                Stage A: checks, overfit test, DDP throughput benchmark
src/train.py                    Stage B: DDP training, logging, checkpoints, plots, final evaluation
src/evaluate.py                 evaluate any checkpoint (val threshold -> test once)
src/infer.py                    frame scores for a folder of frames
data/DoTA/                      dataset/ (official annotations+splits), dota/frames/, cache_128/, logs/
outputs/r2plus1d_scratch/       checkpoints, logs, predictions, plots, reports, config, manifest
```

## Exact commands
```bash
# 0. environment (Python 3.12, CUDA 13 build of PyTorch)
pip install -r requirements.txt
# Kaggle API token in ~/.kaggle/ (needed for the dataset mirror)

# 1. dataset: download (resumable, ~55 GiB, ~50 min at 20 MB/s) -> CRC verify -> extract
python tools/download_dota.py --root data/DoTA
#    official annotations/splits come from the DoTA git repo:
git clone --depth 1 https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly /tmp/dota_repo
mkdir -p data/DoTA/dataset && cp -r /tmp/dota_repo/dataset/. data/DoTA/dataset/
(cd data/DoTA/dataset && unzip -n DoTA_annotations.zip)

# 2. validate against official annotations (writes the permanent manifest)
python tools/validate_dota.py --frames data/DoTA/dota/frames --official data/DoTA/dataset \
  --mirror-anno data/DoTA/dota-anno/annotations --out outputs/r2plus1d_scratch/dataset_manifest.json --workers 30

# 3. frame cache (~22 GB, ~2 min with 30 processes)
python tools/build_cache.py --workers 30

# 4. Stage A preflight
python -m src.preflight --mode checks
torchrun --standalone --nproc_per_node=2 -m src.preflight --mode bench --bs 64 --steps 250 --warmup 50 --workers 12

# 5. Stage B full training (2 GPUs, DDP) — includes final val->test evaluation of best.pth
torchrun --standalone --nproc_per_node=2 -m src.train --config configs/r2plus1d_scratch.yaml
#    resume after interruption (continues mid-epoch from checkpoints/last.pth):
torchrun --standalone --nproc_per_node=2 -m src.train --config configs/r2plus1d_scratch.yaml --resume
#    (the reported run disabled early stopping from epoch 7: add  --set train.early_stopping_patience=0)

# 6. (re-)evaluate a checkpoint / run inference
torchrun --standalone --nproc_per_node=2 -m src.evaluate --ckpt outputs/r2plus1d_scratch/checkpoints/best.pth
python -m src.infer --ckpt outputs/r2plus1d_scratch/checkpoints/best.pth \
  --frames data/DoTA/dota/frames/<video_id>/images --out scores.csv

# 7. post-hoc per-category analysis (accident type x ego x day/night, video-bootstrap 95% CIs; CPU only)
python tools/per_class_analysis.py --split test --tag best
```

## Results
Final report: `outputs/r2plus1d_scratch/reports/final_report.md`. Test AUC 0.8179 [0.808, 0.828] and
AP 0.7640 on the Simple-TAD frame set, with the best checkpoint at epoch 4 (val AUC 0.8279).
Published-number provenance: `reports/comparison_sources.md`.
Overrides without editing the YAML: `--set train.epochs=10 data.num_frames=16 output_dir=outputs/exp16`.
A run refuses to start in a non-empty output dir unless `--resume` (or `--overwrite`) is given.

## TIME-VAD from scratch (Colab A100, 2026-12-14)
Final report: `outputs/time_vad_scratch/reports/final_report.md`. Pipeline: `colab/timevad_pipeline.sh` (encoder →
10-crop features → official TIME-VAD head → validation selection → test + official `evaluate_dota.py`).

| DoTA test, correct per-video GT | AUC all frames | AUC t>=15 |
|---|---|---|
| Encoder alone (R(2+1)D-18 + 768-d, 10-crop) | 0.8506 | 0.8307 |
| TIME-VAD head, largest-K (Table III ablation) | 0.7560 | 0.7246 |
| TIME-VAD head, least-K (paper design, selected on val) | 0.6828 | 0.6326 |

The official `evaluate_dota.py` scores almost every video against the first video's labels: it gives 0.506 / 0.249
for the two heads above. Figures: `python tools/timevad_report_plots.py`.

## Data source and protocol (details in `outputs/r2plus1d_scratch/reports/`)
- Official frames on Google Drive return 404 and 0/184 YouTube sources remain (`dataset_blocker.md`).
  The Kaggle mirror `uom200399g/dota-dataset` was used and validated (`dataset_validation.md`):
  4,677/4,677 official videos, annotation JSONs byte-identical, every labeled frame present and decodable.
- Splits: official train (3,275) -> 2,947 train / 328 validation videos (seeded, video-level);
  official test (`val_split.txt`, 1,402 videos) used **only** for the final evaluation.
- Ground truth: per-frame `labels[t].accident_id > 0` (as Simple-TAD).
- Window for frame t: frames [t-7..t] at 10 FPS; frame 0 repeated for t < 7.
- Primary metric: frame-level AUC-ROC on Simple-TAD's frame set (test frames t >= 15, 121,717 frames,
  identical to `frame_level_anno_val.csv`); also reported on all frames and on t >= 7.
- Threshold for precision/recall/F1/confusion: F1-optimal on validation, applied unchanged to test.
- DoTA clips come from ~180 YouTube source videos. In the official split, 1,399/1,402 test clips share a source
  video with training clips. This is a benchmark property, not leakage introduced here; clip-level overlap is 0.
