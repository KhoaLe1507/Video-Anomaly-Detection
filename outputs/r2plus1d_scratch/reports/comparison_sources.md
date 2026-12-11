# Provenance of published DoTA numbers used for comparison (verified 2026-11-22)

## Source of "R(2+1)D 81.5%"
Orlova, Kerssies, Englert, Dubbelman, "Simplifying Traffic Anomaly Detection with Video Foundation Models",
ICCV Workshops 2025, arXiv:2507.09338 (v2), **Table 2**, column DoTA->DoTA AUC-ROC.
Row: `R(2+1)D [45] | 81.5 | 76.4 (D2K->DoTA) | 78.8 (D2K->D2K) | 78.4 (DoTA->D2K) | 27 M params`.
Read from the arXiv HTML version. The supplementary PDF (R(2+1)D implementation details) returned HTTP 403 and was not read.

## Their R(2+1)D setting vs ours
| Item | Simple-TAD R(2+1)D (Table 2) | This run |
|---|---|---|
| Model | "R(2+1)D [45]", 27 M params; implementation adopted from CycleCrash [8] (per paper text); depth not stated | torchvision r2plus1d_18, 31.3 M params (so not the same network) |
| Initialization | not stated explicitly for R(2+1)D ("when possible, we select variants pre-trained on Kinetics-400") | random (weights=None) |
| Input | 16 x 224 x 224 at 10 FPS (paper: "All Video ViTs and R(2+1)D are trained on sliding windows of size 224x224x16 at 10 FPS") | 8 x 112 x 112 at 10 FPS |
| Training | VideoMAE HMDB51 recipe, 50 epochs (5 warmup), 50K samples/epoch, batch 56 | 30 epochs x 300,970 windows, batch 128, AdamW + cosine |
| Train videos | official `train_split.txt` (3,275), from code `datasets_frame.py` | 2,947 (10% of official train held out for validation) |
| Eval split | official `val_split.txt` (1,402 videos) | same |
| Checkpoint selection | best AUC-ROC on the "validation" set. In code (`datasets_frame.py`, `build_frame_dataset`), **DoTA validation and test both use `val_split.txt`**, i.e. selection is on the evaluation split | best val AUC on held-out train videos; test evaluated once |
| Frame set / GT | `frame_level_anno_val.csv` (frames t>=15, label accident_id>0) | identical frame set (121,717 frames) and GT |

## Likely identity of Simple-TAD's R(2+1)D (inference)
Simple-TAD states that it adopts the implementation from CycleCrash [8]. CycleCrash's `src/get_model.py`
(github.com/DeSinister/CycleCrash) builds R(2+1)D as
`torch.hub.load('facebookresearch/pytorchvideo', 'r2plus1d_r50', pretrained=True)` with `blocks[-1].proj = Identity`,
followed by BN + ReLU + fc + Dropout(0.25).
- This is a 50-layer bottleneck R(2+1)D with 2048-d features, pretrained on Kinetics-400.
- PyTorchVideo lists it at ~28.1 M parameters. That figure is recalled from its model zoo and was not counted here (the counting command was not run). Without the 400-class head it is ~27.3 M, consistent with the "27 M" in Table 2.
- This identification has not been confirmed by Simple-TAD's supplementary material.

## Consequences for comparison
- The evaluation protocol is the same: same test videos, same frame set, same labels, same metric.
- Their numbers are **best-over-epochs on the test split** (optimistically biased). Ours is a single, pre-selected checkpoint.
- Their model also differs in architecture size, input (2x frames, 4x pixels), likely initialization, and training data (+11% videos).
- So 81.8 vs 81.5 is **not** a like-for-like comparison of R(2+1)D implementations. With a 95% video-bootstrap CI of [80.8, 82.8] for our test AUC, the two numbers are statistically indistinguishable in any case.
- Simple-TAD foundation-model rows (83.7-88.4 MODEL_ZOO; 86.4-88.4 DAPT in Table 2) are pretrained (Kinetics / VideoMAE / DAPT) and use the same selection procedure.
- Rows marked "†From prior work" in Table 2 (TTHF 84.7, PromptTAD 83.9, ISCRTAD 86.2) come from other papers whose protocols were not verified here.
- Original DoTA paper (Yao et al., arXiv:2004.03044) benchmarks are unsupervised VAD (AUC/STAUC), a different task setting. Not comparable to this supervised classifier.
