# Dataset acquisition blocker — DoTA (checked 2026-11-20)

## Official extracted frames (Google Drive) — all HTTP 404
| Resource (from official README) | ID | Result |
|---|---|---|
| 55 GB frames (single file, 2021) | 1RQp4hOP9X7TW6S3_vbqZvFSkrbbFzrRj | 404 (view page + uc download) |
| Split frames folder (5x10GB + 5GB, 2023) | 1_WzhwZC2NIpzZIpX7YCvapq66rtBc67n | 404 (gdown + folder page) |
| Removed long videos folder | 1uSdyNu8XM_QV6y9r4tpxN7iNNNAgWy9P | 404 |
| FOL extracted features | 1IVCedrlPg03Fsg4tqDA2cWYlcdrsKUsp | 404 |
Control: a known-public Drive file from the same machine returned HTTP 200, so this is not a local network issue.

## Original YouTube videos (documented fallback: download_DoTA.py + video2frames.py)
0 / 184 source videos available (146 "unavailable", 38 "removed by the uploader").
Control video (jNQXAC9IVRw) extracted fine with yt-dlp -> not an IP block. Raw results: youtube_probe_2026-11-20.json

## Mirrors checked
- GitHub issues #43, #45, #46, #47 (Oct 2025 - Nov 2026): users report the Drive link dead and ask for access; no maintainer reply.
- tue-mps/simple-tad on Hugging Face: only frame_level_anno_val.csv and half_train_split.txt, no frames.
- Hugging Face dataset search, Kaggle search, web search: no DoTA frame mirror found.

## What is available
Official annotations/metadata/splits (in the git repo): data/DoTA/dataset/
(DoTA_annotations.zip, metadata_train.json, metadata_val.json, train_split.txt = 3275, val_split.txt = 1402).

## Conclusion
RGB frames cannot be obtained through any official or documented channel without contacting the authors.
No access controls were bypassed; no URLs were invented. No training was performed and no metrics exist.
