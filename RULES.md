# SurfaceGuard AI – project rules

Working rules for the Kaggle competition "SurfaceGuard AI: Industrial Surface Anomaly Segmentation" and the DL & GenAI course project built on it (Subham Bhat, Jadavpur University). Read this before changing any notebook or submitting.

## 1. Task and metric
- Data path: `/kaggle/input/competitions/industrial-surface-defect-detection/public`. 11,393 train and 3,000 test images, each 128×800 (H×W).
- For every image, predict 4 defect types (`defect_a` … `defect_d`) as column-major, 1-indexed RLE masks. An empty mask is a single space `" "`.
- Metric: 70% foreground Dice + 20% false-positive score + 10% empty-prediction accuracy.
- Train positive rates: a 9.5%, b 2.7%, c 36%, d 15%. My estimate of the test rates: a ≈ 18–20%, b ≈ 6%, c ≈ 41%, d ≈ 35%. The shift is a measured estimate, not a known fact.
- The dataset looks like a half-resolution Severstal Steel Defect clone.

## 2. Course requirements (non-negotiable)
1. At least 3 unique models, including one trained from scratch and one pretrained.
2. Every model has a Weights & Biases run (`WANDB_API_KEY` as a Kaggle secret; project name in `WANDB_PROJECT`).
3. GitHub commit history spanning more than 3 weeks.
4. A report and a viva.
5. Final submission: **18 Nov 2026**.

## 3. Validation rules
- 5-fold `StratifiedKFold(random_state=42)`, stratified on the 4-bit presence pattern. **Never change the split**; all checkpoints and OOF numbers depend on it.
- OOF proxy = mean over classes of 0.7·(mean positive-pair Dice) + 0.3·(negative-pair empty rate). It tracks the leaderboard with a stable offset of about −0.004 (OOF 0.671 ↔ LB 0.671–0.674).
- Single-model run-to-run noise is about ±0.005. A change smaller than that is not evidence.
- Accept a change only if it is a measured OOF gain, not a plausible-sounding one. Keep a group in the ensemble only if it raises OOF by more than 0.002.
- Train has 304 near-duplicate pairs, so random-fold CV is slightly optimistic. The test set has none, so there is no leak to exploit.

## 4. Model recipe (current)
- `segmentation_models_pytorch` 0.5.0. Four-channel sigmoid output plus an auxiliary classification head.
- Loss: 0.4·BCE + 0.3·per-image soft Dice on positives + 0.3·batch Dice + 0.2·cls BCE. The `LV` variant swaps in Lovász (0.3·BCE + 0.2·img-Dice + 0.2·batch-Dice + 0.3·Lovász + 0.2·cls).
- AdamW lr 4e-4, OneCycleLR, AMP, EMA 0.999, 30 epochs, patience 10, flip TTA (3 flips).
- Arch labels: `Unet` (base), `UnetHR` (2× vertical upscale via `VScale`), `UnetHR3LA` (3× + light aug), `UnetLA`, `UnetHRPL` (pseudo-label), `FPNLV` (FPN + Lovász), `UnetSC` (from scratch).
- Group ids: 0 base, 1 HR, 2 HRPL, 3 LA, 4 FPN, 5 scratch. The ensemble is a mean within a group, then an equal-weight mean across groups.
- Post-processing that is kept: decoupled extent/detection thresholds plus a max-prob gate (`tune2`), and the learned per-image extent (`post2`, about +0.003 OOF).

## 5. Things that have been tried and do not help (do not repeat)
- More folds or more seeds: no meaningful gain.
- Shape post-processing (v10 `discover`): min-size, fill, close, dilate, erode and per-component max-prob give ≤ +0.0003 OOF. bbox (−0.04) and convex hull (−0.01) hurt, because the masks are irregular (bbox fill 0.57–0.68, solidity 0.84–0.92).
- Duplicate matching against train: no test–train duplicates above 0.995 correlation.
- Light augmentation and 3× vertical scale: the train–holdout gap widens (0.044 → 0.059) with no held-out gain; 3×+LA+40 epochs gives only +0.0044 over base on fold 0.
- Pooled-metric hypothesis: rejected (it would predict an LB of about 0.717 vs the observed 0.674).
- Pseudo-labels (one round, v6): not better on the clean holdout.
- Where the loss is: perfect detection would give OOF 0.7013; perfect segmentation would give 0.8571. Mask quality (smallest-quartile defects: recall 0.54–0.61, Dice 0.43–0.45, predicted area about 2.1× the true area) is the bottleneck.

## 6. Best scores so far
| Submission | LB |
|---|---|
| 5 base + 4 HR folds (v6 run) | **0.6742** (best) |
| v10 base-only | 0.67118 |
| v7 base-only | 0.6672 |
| earlier runs | 0.65596, 0.66777, 0.66974, 0.67297 |

Do not claim a target the data cannot support. 72+ is a goal, not a promise.

## 7. Running on Kaggle
- Hardware: T4×2, about 30 GPU h/week, Internet ON. Each model trains in its own subprocess.
- Known issue: RAM grows about 1.8 MB per optimizer step, and a worker is killed near 31 GB. The cause is unconfirmed. Mitigations in v11: `MALLOC_ARENA_MAX=2`, `pin_memory=False`. Watch the "RAM used" figure in the per-epoch log.
- Checkpoints (`ck_<arch>-<encoder>-f<fold>.pth`) must be re-attached as Input in every new session. Without them everything retrains (a base fold ≈ 1.3 h, a FPN fold ≈ 1.4 h, 3×HR ≈ 4 h).
- Kaggle sessions are time-limited. The `TIME_BUDGET_H` guard (9.5 h) skips a model that would not finish.
- `RUN` modes of `surfaceguard_v11_cell.py`: `new` (train scratch + FPN+Lovász, then final), `final11` (final only), `post2`, `discover`, `pilot`, `rest`, `lightaug`.
- `RUN = "pilot"` writes no `submission.csv` by design; only the final stages do.

## 8. Submission checklist
1. Confirm the log's `submission.csv` row count equals the sample submission's, and that the non-empty rates per class are plausible against the estimates in section 1.
2. Submit the plain `submission.csv` first.
3. Submit `submission_adabn.csv` only if the `[AdaBN check]` lines say "harmless" and its non-empty rates are closer to the estimated test prevalence.
4. Keep the 0.6742 submission selected as the fallback until something beats it on the leaderboard.
5. Log what was submitted, the OOF proxy, and the LB score in the run notes and the report.

## 9. Housekeeping
- Commit every notebook version to GitHub with a message saying what changed and the measured OOF/LB result. Do not rewrite history.
- Keep cell versions as separate files (`surfaceguard_vN_cell.py`); never edit an old version in place.
- When a number is an estimate or a guess, label it as such in the report.
