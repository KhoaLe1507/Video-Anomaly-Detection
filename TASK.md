# TASK: Full Reproduction of R(2+1)D-18 on DoTA — 100% From Scratch

You are a Senior Deep Learning Research Engineer specializing in Video Understanding, Spatio-Temporal CNNs, and reproducible PyTorch experiments.

Your task is to **automatically download, prepare, train, evaluate, and document a complete R(2+1)D-18 experiment on the DoTA benchmark**.

The primary objective is to maximize frame-level AUC-ROC under a strict 24-hour training budget using 2× NVIDIA RTX 5060 Ti 16GB.

**IMPORTANT: All learned parameters must be initialized from scratch. No pretrained checkpoints are permitted anywhere in the pipeline.**

You must implement and execute the project, not merely describe how it could be implemented.

---

## 1. Official References

Read and inspect the following sources before implementation:

**DoTA official dataset:**
https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly

**R(2+1)D architecture paper:**
https://arxiv.org/abs/1711.11248

**PyTorch official VideoResNet implementation:**
https://github.com/pytorch/vision

**PyTorch official video classification training:**
https://github.com/pytorch/vision/blob/main/references/video_classification/train.py

**Simple-TAD (DoTA processing and evaluation reference):**
https://github.com/tue-mps/simple-tad

Use the official implementation where possible.

Do not assume the Torchvision R(2+1)D-18 variant is identical to the model evaluated in Simple-TAD.

## 2. Hardware and Strict Constraints

Available hardware:

- 2× NVIDIA RTX 5060 Ti
- 16GB VRAM per GPU
- PyTorch + CUDA
- Maximum training budget: 24 hours, including all learned pretraining stages if any

Absolute requirements:

1. All neural network weights must start with random initialization.
2. Do NOT load ImageNet, Kinetics-400, CLIP, YOLO, RAFT, VideoMAE, or any other pretrained weights.
3. Do NOT use features extracted by pretrained models.
4. Every learned network component must be trained from scratch.
5. No frozen pretrained backbone.
6. Existing PyTorch architecture definitions are allowed.
7. Do not train on test labels or use test performance for hyperparameter selection.
8. Save intermediate results continuously.
9. Never fabricate AUC, training times, GPU measurements, or evaluation results.

Use BF16/FP16 mixed precision when supported.

Use DistributedDataParallel (DDP) if it improves throughput on the available GPUs.

## 3. AUTOMATIC DoTA DATASET DOWNLOAD AND PREPARATION

**This is mandatory. Do not assume the dataset is already available.**

The agent must automatically acquire and prepare the dataset.

### Step 3.1 — Locate Official Dataset

Inspect the DoTA official GitHub repository and its README.

Find the actual download links for:

- Extracted RGB frames (10 FPS)
- Official metadata and annotations
- Train/test split definitions

The extracted frames are approximately 55GB in download size.

Prefer the official extracted-frames release rather than downloading and decoding the original YouTube videos.

Do NOT invent download URLs.

If a link is outdated, inspect official project pages and documented mirrors before concluding that the dataset is unavailable.

Do not bypass authentication or access restrictions. If access requires credentials or acceptance of terms, report the blocker precisely.

### Step 3.2 — Automatic Download

Implement a reusable dataset downloader with:

- Resumable downloads
- Automatic retries with exponential backoff
- Verification of downloaded files
- Checksum validation when official checksums exist
- Detection of incomplete or corrupted archives
- Support for multipart archives
- No unnecessary repeated downloads
- Download progress logging

Before downloading:

1. Check whether DoTA already exists locally.
2. Check available disk space.
3. Estimate required download, extraction, and temporary storage.
4. Target approximately 120–160GB of free disk space when retaining both archives and extracted frames; verify the actual requirements.
5. Do not delete existing user files.
6. Warn clearly if disk capacity is insufficient.

After successful extraction, archives may be deleted only after dataset integrity has been verified and the files are confirmed to be reproducibly obtainable again.

### Step 3.3 — Dataset Validation

Validate:

- Number of videos
- Number of frames per video
- Train/test split
- Annotation availability
- Temporal anomaly boundaries
- Normal/anomaly label distribution
- Missing or corrupted frames
- Video IDs matching metadata

Expected official dataset scale:

- Total: 4,677 videos
- Train: 3,275 videos
- Test: 1,402 videos

Investigate and document any discrepancy.

Create a manifest containing dataset source, version, split, frame counts, annotation counts, and file-integrity status.

Save this manifest permanently.

## 4. Model Architecture

Use Torchvision R(2+1)D-18.

```python
import torch.nn as nn
from torchvision.models.video import r2plus1d_18

model = r2plus1d_18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
```

Input:

```text
[B, 3, T, H, W]
```

Initial configuration:

- 8 frames per input window
- RGB
- 112×112 resolution
- Binary classification head
- Cross-Entropy Loss
- Random initialization for all learnable parameters

The dataloader should support 16-frame windows for later experiments.

Verify:

- Model parameter count
- Trainable parameter count
- Forward/backward pass
- Gradient propagation throughout the network
- No external checkpoint loading

## 5. DoTA DataLoader

Implement an efficient dataloader for the official extracted frames.

For a temporal window:

```text
Input:  Frames [t-7, ..., t]
Target: Ground-truth anomaly label at frame t
Output: P(Anomaly at frame t)
```

Requirements:

- Preserve temporal order.
- Use video-level separation between train and validation.
- Follow official annotation index conventions.
- Handle incomplete initial windows consistently.
- Use efficient decoding and caching when appropriate.
- Apply temporally consistent spatial augmentations.
- Handle class imbalance.
- Make training sampling reproducible with a fixed seed.
- Use the original DoTA annotation protocol by default.
- Document any deviation from official sampling or evaluation.

Do not mix windows from the same video across train and validation.

## 6. Training Configuration

Start with:

```yaml
model: r2plus1d_18
pretrained: false

num_frames: 8
input_size: 112
num_classes: 2

optimizer: adamw
learning_rate: 0.0003
weight_decay: 0.01

scheduler: cosine
warmup_epochs: 2

epochs: 30
batch_size_per_gpu: auto
gradient_accumulation: auto

mixed_precision: true
gradient_clip_norm: 1.0

seed: 42
early_stopping: true
checkpoint_metric: validation_auc

max_training_hours: 24
```

These values are starting configurations, not verified optimal hyperparameters.

### Stage A — Preflight

Before full training:

1. Detect and report GPU information.
2. Verify CUDA compatibility.
3. Run a model forward/backward smoke test.
4. Verify the actual dataloader.
5. Perform a small overfitting test.
6. Benchmark at least 200 steps after warmup.
7. Measure actual training throughput.
8. Measure GPU peak memory.
9. Estimate full training duration.

### Stage B — Full Training

Use the measured throughput to determine the feasible training budget.

Optimize validation AUC within 24 hours.

Do not blindly run 30 epochs if they cannot fit within the budget.

Reserve time for final evaluation and saving results.

Use validation AUC for checkpoint selection and early stopping.

## 7. MANDATORY: PERSISTENT EXPERIMENT LOGGING

**Every important training result must be saved to disk immediately.**

Do not rely on terminal output alone.

Create an experiment directory:

```text
outputs/
└── r2plus1d_scratch/
    ├── checkpoints/
    │   ├── best.pth
    │   ├── last.pth
    │   └── periodic/
    ├── logs/
    │   ├── train_steps.csv
    │   ├── epoch_metrics.csv
    │   ├── gpu_metrics.csv
    │   └── training.log
    ├── predictions/
    │   ├── validation/
    │   └── test/
    ├── plots/
    ├── reports/
    ├── config.yaml
    ├── environment.json
    └── dataset_manifest.json
```

### 7.1 Step-Level Logging

Log at configurable intervals, for example every 50–100 optimizer steps.

Save:

- Global step
- Epoch
- Training loss
- Learning rate
- Batch size
- Gradient norm
- GPU memory usage
- Samples/second
- Seconds/step
- Elapsed training time
- Estimated remaining training time

Store these metrics in CSV or JSONL.

Flush files periodically so unexpected termination does not lose recent measurements.

### 7.2 Epoch-Level Logging

**After every epoch**, save:

| Metric | Required |
|---|---|
| Epoch number | Yes |
| Train loss | Yes |
| Train accuracy | Yes |
| Train AUC | When computationally feasible |
| Validation loss | Yes |
| Validation AUC-ROC | Yes |
| Validation AP | Yes |
| Validation F1 | Yes, threshold selected appropriately |
| Learning rate | Yes |
| Epoch duration | Yes |
| Total elapsed time | Yes |
| Peak GPU memory | Yes |
| Best AUC so far | Yes |

Save all epoch metrics to:

`outputs/r2plus1d_scratch/logs/epoch_metrics.csv`

Never overwrite previous epoch records during normal execution.

If a metric cannot be computed, record N/A and explain why.

### 7.3 Checkpoint Saving

Save:

**best.pth**
- Model checkpoint achieving the highest validation AUC.
- Updated whenever validation AUC improves.

**last.pth**
- Latest recoverable training state.
- Saved after every epoch and periodically during long epochs.

**periodic checkpoints**
- Optional checkpoints saved every few epochs.
- Keep a configurable retention limit to avoid excessive disk usage.

Each recoverable checkpoint should contain:

- Model state
- Optimizer state
- Scheduler state
- Mixed-precision scaler state, if applicable
- Epoch and global step
- Best validation AUC
- Configuration
- Random number generator states where feasible

Use atomic checkpoint writes to avoid corruption if training is interrupted.

Support correct checkpoint resume.

Never load an external pretrained checkpoint.

### 7.4 Automatic Plots

Generate and save:

1. Training loss vs. epoch
2. Validation loss vs. epoch
3. Validation AUC vs. epoch
4. Learning rate schedule
5. Training throughput over time
6. GPU memory usage
7. Final ROC curve
8. Final precision-recall curve
9. Final confusion matrix at a validation-selected threshold

Update training curves after every epoch.

Store figures in `outputs/r2plus1d_scratch/plots/`.

### 7.5 Experiment Summary

Maintain a machine-readable experiment summary.

It must include:

- Model and architecture
- Random seed
- Dataset version and split
- Parameters
- Frames/window
- Resolution
- Completed epochs
- Training duration
- Current best validation AUC
- Best checkpoint path
- Hardware information
- Actual throughput
- Training status

Update this summary after every epoch.

## 8. Evaluation Protocol

Primary evaluation metric:

**Frame-level AUC-ROC on DoTA.**

Also calculate:

- Average Precision
- Precision
- Recall
- F1
- Confusion matrix, using a threshold chosen on validation data

For each evaluated frame, save:

```text
video_id
frame_id
timestamp
ground_truth
anomaly_score
```

Save all raw frame-level predictions.

Important:

- Aggregate distributed predictions correctly across both GPUs.
- Avoid duplicate predictions from distributed samplers.
- Preserve temporal ordering.
- Use the validation split to select checkpoints and hyperparameters.
- Evaluate the official test set only after final model selection.
- Document any evaluation exclusions or deviations.
- Do not claim spatial localization or STAUC for this binary classifier.
- Explicitly distinguish supervised scratch training from the unsupervised VAD protocol of the original DoTA paper.

Compare with published AUC results, but clearly distinguish pretrained and scratch training.

Do not report the published R(2+1)D AUC of 81.5% as if it were achieved by this scratch experiment.

## 9. Reliability Requirements

The pipeline must be robust to:

- Interrupted downloads
- Interrupted training
- CUDA out-of-memory errors
- Corrupted individual frames
- Worker crashes
- Insufficient disk space
- Missing checkpoints
- Incomplete output files

Where recovery is possible, resume without repeating completed work.

Never silently skip failed steps or fabricate metrics.

Do not overwrite previous experiments unless explicitly configured.

## 10. Required Final Deliverables

Provide a complete executable project containing:

- Automatic dataset downloader
- Dataset preparation and validation
- DoTA dataloader
- R(2+1)D-18 model
- Training script
- Evaluation script
- Inference script
- YAML configuration
- Dependency requirements
- README with exact commands
- Best and latest checkpoints
- Epoch-by-epoch training metrics
- Training plots
- Saved validation/test predictions
- Final experimental report

The final report must contain:

| Field | Result |
|---|---|
| Architecture | R(2+1)D-18 |
| Initialization | Random |
| Pretrained weights | None |
| Dataset | DoTA |
| Total training time | Measured |
| Epochs completed | Measured |
| Best validation AUC | Measured |
| Final test AUC | Measured |
| Final test AP | Measured |
| Peak VRAM | Measured |
| Throughput | Measured |
| Best checkpoint | Path |

Include the final configuration, learning curves, convergence discussion, and any deviations from the original paper.

## 11. Execution Order

Follow this exact sequence:

1. Inspect current workspace and hardware.
2. Read official repositories and dataset documentation.
3. Check disk space.
4. Automatically download DoTA extracted frames and annotations.
5. Verify dataset integrity.
6. Prepare training and validation splits.
7. Implement R(2+1)D-18 and dataloader.
8. Run smoke tests.
9. Verify all network weights are randomly initialized.
10. Benchmark throughput.
11. Calculate a feasible training schedule under 24 hours.
12. Run training.
13. Save logs and metrics continuously.
14. Save best/last checkpoints.
15. Perform final evaluation.
16. Export all figures, raw predictions, and final reports.

Do not stop after generating source code if the environment supports actual execution.

If training cannot proceed because of missing resources, provide the exact blocker and preserve all completed artifacts.

**Success criteria: a reproducible, fully scratch-trained R(2+1)D-18 on DoTA, with verifiable AUC results, complete logs, recoverable checkpoints, and total training duration within 24 hours.**


## Fully Autonomous Training Execution

After completing the pilot training phase, automatically proceed to full training without waiting for manual confirmation.

Use the measured throughput, GPU memory usage, and training stability to select an appropriate configuration within the strict 24-hour total training budget.

If the pilot succeeds, immediately begin full training.

If the pilot reveals technical issues, attempt reasonable fixes, rerun the necessary checks, and proceed once the pipeline is stable.

Save pilot metrics, configuration decisions, checkpoints, and full-training results to disk.

Do not stop merely to request approval between pilot and full training.

Do not treat an initial validation AUC near 0.5 as automatic failure; first verify that loss, labels, gradients, and training behavior are reasonable.

Reserve time for final evaluation and report generation.

If the environment supports uninterrupted long-running training, execute the complete workflow autonomously. If the execution environment cannot sustain a long-running process, preserve the current state and provide an exact resume command instead of claiming that training will continue automatically.