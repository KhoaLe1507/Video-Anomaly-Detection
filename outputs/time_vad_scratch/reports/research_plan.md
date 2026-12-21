# Research plan — online traffic anomaly detection on DoTA, trained from scratch

> **2026-12-15:** the C2 and C3 designs and the experiment order below are superseded by `proposed_method.md`. The C4 2×2 table still applies.

Agreed with the user on 2026-12-15. Nothing in C2–C4 has been trained yet. Each target below is a hypothesis.

## Contributions

| | Contribution | Status |
|---|---|---|
| C1 | Failure analysis and protocol audit | Measured. Prior work: `literature_review.md`. |
| C2 | Online temporal module that fixes the boundary errors (F1) and narrows the online–offline gap (F0) | To do |
| C3 | Small-object and non-ego accidents (F2) | To do. **Overlaps PromptTAD** (see `prompttad_analysis.md`); proposed as a supporting component, user to decide |
| C4 | Are pretrained weights necessary for C2 and C3? | To do. Runs across C2 and C3. |

## Design evidence comes from validation, not test

The first failure analysis used test videos. Designing methods from it would leak test information, so it was repeated on the 328 validation videos (`failure_analysis_val/`). The profile is the same:

| | Validation | Test |
|---|---|---|
| AUC, encoder alone, 10-crop, all frames | 0.8564 | 0.8506 |
| Share of wrongly ordered pairs whose normal frame is within 2 s of the accident | 65.3% | 65.1% |
| Small / large anomalous object | 0.797 / 0.903 | 0.797 / 0.890 |
| Non-ego / ego | 0.790 / 0.901 | 0.800 / 0.886 |

From here on, all design choices use validation. Test is used once per final model.

## C2 — online temporal module (F0 + F1)

1. **Measure the gap first.** Train the same temporal head twice on frozen encoder features with frame labels: causal and bidirectional. Gap = AUC(bidirectional) − AUC(causal).
2. **If the gap is worth closing:** add phase targets (normal / precursor / anomaly / post), time-to-start regression, and distillation from the bidirectional teacher to the causal student.
3. **Report:** AUC, share of the gap recovered, boundary error share, and an early-warning metric.

**Prior art to position against:** MOVAD (causal LSTM memory), Simple-TAD code (soft boundary labels, time-to-anomaly vector), and online action detection work on distillation and future prediction. Phase targets still need a literature search before any novelty claim.

**Cross-fitting constraint.** The three encoders were trained independently, so their 768-d feature spaces are not interchangeable. A head trained on fold-encoder features cannot be applied to encoder_full features. Two valid options:
- (a) one head per fold encoder, with that same encoder used on validation and test, then average the two;
- (b) encoder_full for everything, accepting that its training features are over-confident.

Both are compared on validation.

## C3 — small and non-ego accidents (F2)

**Prior art:** PromptTAD already supervises with DoTA boxes and reports a small-object subset. What is left: no detector at test time, direct box supervision on the feature map, no pretraining, size and ego separated. Compare against a PromptTAD-style object loss.

1. **Diagnostic, inference only:** score a zoomed crop around the annotated box on validation videos. If the small-object group does not improve, resolution is not the bottleneck.
2. **Method:** 16:9 input at higher resolution, a frame-difference motion stream, and the training-set boxes as auxiliary supervision. Boxes are never used at test time.
3. **Report:** AUC for small vs large and non-ego vs ego, not only overall AUC.

## C4 — is pretraining necessary?

**Question:** how much of the gap to a pretrained model can C2 and C3 recover without any pretrained weights?

| | Without C2, C3 | With C2, C3 |
|---|---|---|
| From scratch | A | B |
| Pretrained (same R(2+1)D-18, Kinetics), control only | C | D |

- Pretraining gap before: C − A. After: D − B. C4 holds if D − B is clearly smaller than C − A.
- The pretrained rows are a control for the claim. They are not part of the proposed system.
- Same data, input size, schedule search and evaluation in all four cells.

**Where we stand** (t ≥ 15, published numbers from Simple-TAD Table 2; different clip length and resolution, so indicative only):

| Model | AUC |
|---|---|
| R(2+1)D-18 from scratch, ours, 1 view | 0.8179 |
| R(2+1)D, Simple-TAD (represents fully-supervised pretraining; 16 frames, 224 px) | 0.815 |
| MOVAD (pretrained Video Swin) | 0.822 |
| DAPT-VideoMAE-S / B / L (pretrained) | 0.864 / 0.879 / 0.884 |

The distance to the best pretrained model is about 6.6 points. Matching it from scratch is unlikely; the testable claim is how much of it can be recovered.

## Compute

- The laptop holding this repo has no NVIDIA GPU (Intel Iris Xe, 16 GB RAM). The 2 × RTX 5060 Ti used for the baseline are in a separate Linux machine.
- Colab balance: 58.52 CU, about 6 A100 hours at 9.59 CU/h.
- The 10-crop features were deleted with the VM and must be extracted again.

## Order

1. C2 step 1 (gap measurement) and the C3 diagnostic. Both reuse the existing encoders.
2. C2 step 2, only if the gap justifies it.
3. C3 training, only if the diagnostic supports it.
4. C4 2×2 table, last, with the final C2 and C3 settings.
