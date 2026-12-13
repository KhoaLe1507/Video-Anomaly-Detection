# Official TIME-VAD code (used unmodified, not committed here)
- **Source:** https://github.com/sumitmishra209/TIME-VAD at commit `4300de98055c80fc646b334d5123dbb56a174fb4`.
- **Fetching:** `tools/fetch_timevad.sh` clones it into `third_party/TIME-VAD/`. The code is not committed to this
  repository because the authors' license allows research and academic use only.
- **Use:** `src/timevad/` imports its `model.py` (DTCA + MLP head), `train.py` (official losses and training step),
  `utils.py`, `dataset.py` and `evaluate_dota.py` unchanged. In their place it supplies from-scratch features and
  anchors.
- **Deleted after cloning:** `data/clip_features{1,2}.npy`. These are the CLIP text-anchor embeddings, the output of
  a pretrained text encoder, and are deliberately not used.
- **Used from the repo:** `data/DOTA/test_labels.npy` and `DOTA_val.list`, which define the authors' test ground
  truth and video order.
