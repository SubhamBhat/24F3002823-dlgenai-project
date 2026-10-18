"""
========================================================================================
SurfaceGuard AI – Fast Re-Tuner (No Inference Needed)
========================================================================================
Loads the SAVED probability maps from disk (saved by generate_final_submission.py),
then retunes thresholds using TRUE per-pixel Dice (matching the competition metric),
and regenerates all submission CSVs.

This script runs in ~30 minutes (no GPU inference needed — just threshold grid search).
========================================================================================
"""

import os, time, copy, warnings, json
import numpy as np, pandas as pd, torch, cv2
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")

# ------------------------------ CONFIG ------------------------------
ROOT = os.path.abspath("industrial-surface-defect-detection/public")
TRAIN_DIR  = os.path.join(ROOT, "train")
TRAIN_CSV  = os.path.join(ROOT, "train.csv")
SAMPLE_SUB = os.path.join(ROOT, "sample_submission.csv")
CACHE      = os.path.abspath("cache_local")
PROBS_FILE = os.path.join(CACHE, "test_probs.npz")   # saved probability maps
OOF_FILE   = os.path.join(CACHE, "oof_probs.npz")    # saved OOF probability maps

DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
N_FOLDS = 5

# Threshold grid — pixel-level decision thresholds
PIX_THRS = np.arange(0.05, 0.80, 0.025).tolist()  # 30 values: 0.05 … 0.775
# Min area filter (fraction of image pixels that must be positive to count the prediction)
MIN_FRACS = [0.0, 1e-5, 1e-4, 3e-4, 6e-4, 1e-3, 3e-3, 8e-3]

print("="*80)
print("SurfaceGuard AI – Fast Re-Tuner (Dice-Based Threshold Search)")
print("="*80)

# ------------------------------ Data ------------------------------
df = pd.read_csv(TRAIN_CSV)
df["mask_rle"] = df["mask_rle"].fillna("")
df["pos"] = df["mask_rle"].str.strip() != ""
im0 = cv2.imread(os.path.join(TRAIN_DIR, f"{df.image_id.iloc[0]}.jpg"))
H0, W0 = im0.shape[:2]
N_PIX = H0 * W0

starts = [int(r.split()[0]) for r in df.mask_rle if r.strip()]
RLE_START = 0 if min(starts) == 0 else 1
print(f"Image size: {H0}x{W0} | RLE_START: {RLE_START}")

def rle_decode(rle, shape):
    h, w = shape
    flat = np.zeros(h * w, np.uint8)
    if isinstance(rle, str) and rle.strip():
        a = np.array(rle.split(), dtype=np.int64)
        for st, ln in zip(a[0::2] - RLE_START, a[1::2]):
            flat[st:st + ln] = 1
    return flat.reshape(w, h).T

def rle_encode(mask):
    px = np.concatenate([[0], mask.T.flatten(), [0]])
    runs = np.where(px[1:] != px[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    runs[0::2] += RLE_START - 1
    out = " ".join(map(str, runs.tolist()))
    return out if out else " "

rles = {}
for iid, g in df.groupby("image_id"):
    d = dict(zip(g.defect_type, g.mask_rle))
    rles[iid] = [d.get(k, "") for k in DEFECTS]
IDS = np.array(sorted(rles))
LAB = np.array([[int(bool(r.strip())) for r in rles[i]] for i in IDS])
STRAT = ["".join(map(str, l)) for l in LAB]
SPLITS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(IDS, STRAT))

# Ground-truth masks for OOF evaluation (shape: N_train, H, W, 4)
MASKS_FILE = os.path.join(CACHE, "masks.npy")
if not os.path.exists(MASKS_FILE):
    raise FileNotFoundError(f"Training mask cache not found: {MASKS_FILE}\nRun generate_final_submission.py first to create it.")
MASKS = np.load(MASKS_FILE, mmap_mode="r")   # (N_train, H, W, 4) uint8

# ------------------------------ Load OOF probs ------------------------------
if not os.path.exists(OOF_FILE):
    raise FileNotFoundError(
        f"OOF probability file not found: {OOF_FILE}\n"
        "Run save_probs.py first to generate it from the trained models."
    )

print(f"\nLoading OOF probability maps from {OOF_FILE}...")
oof_data = np.load(OOF_FILE)
oof_segs  = oof_data["segs"]   # (N_train, 4, H, W) float32 in [0,1]
oof_ids   = oof_data["ids"]    # image IDs corresponding to rows
print(f"  OOF probs shape: {oof_segs.shape}")

# Map OOF rows back to training indices
oof_id2row = {iid: i for i, iid in enumerate(oof_ids)}
oof_order  = np.array([oof_id2row[iid] for iid in IDS])  # reorder to match IDS

# ------------------------------ TRUE DICE Threshold Tuning ------------------------------
print("\n" + "="*80)
print("TUNING THRESHOLDS USING TRUE PER-PIXEL DICE (Matches LB Metric)")
print("="*80)

best_thrs = {}   # defect -> (pixel_thr, min_frac, oof_dice)

for ci, defect in enumerate(DEFECTS):
    # Ground-truth for this defect across ALL training images (flattened)
    # shape: (N_train, H*W)
    gt_all = MASKS[:, :, :, ci].reshape(len(IDS), -1).astype(np.float32)
    # OOF probs: reorder to match IDS order
    pr_all = oof_segs[oof_order, ci].reshape(len(IDS), -1)  # (N_train, H*W)

    best = (-1, None, None)
    for thr in PIX_THRS:
        pred_bin = (pr_all >= thr).astype(np.float32)        # (N, H*W)
        for mf in MIN_FRACS:
            # Zero out predictions on images where predicted area < min_frac
            pred_area = pred_bin.mean(axis=1)                 # (N,)
            suppress = pred_area < mf
            pred_final = pred_bin.copy()
            pred_final[suppress] = 0.0

            # Per-image Dice
            inter = (pred_final * gt_all).sum(axis=1)
            union = pred_final.sum(axis=1) + gt_all.sum(axis=1)
            # Dice per image: 2*inter / (pred+gt), with correct handling of both-empty case:
            #   if gt=0 and pred=0 → Dice=1.0 (correct empty prediction)
            #   if gt=0 and pred>0 → Dice=0.0 (false positive)
            #   if gt>0 and pred=0 → Dice=0.0 (false negative)
            dice_per_img = np.where(union == 0, 1.0, 2 * inter / (union + 1e-7))
            mean_dice = dice_per_img.mean()

            if mean_dice > best[0]:
                best = (mean_dice, thr, mf)

    best_thrs[defect] = best
    print(f"  {defect}: OOF Dice={best[0]:.4f}  pix_thr={best[1]:.3f}  min_frac={best[2]}")

oof_total = np.mean([v[0] for v in best_thrs.values()])
print(f"\n>>> TUNED OOF DICE (all 4 defects mean): {oof_total:.4f} <<<")

# ------------------------------ Load Test probs ------------------------------
if not os.path.exists(PROBS_FILE):
    raise FileNotFoundError(
        f"Test probability file not found: {PROBS_FILE}\n"
        "Run save_probs.py first to generate it from the trained models."
    )

print(f"\nLoading test probability maps from {PROBS_FILE}...")
test_data = np.load(PROBS_FILE)
all_segs  = test_data["segs"]   # (N_test, 4, H, W) float32
TEST_IDS  = test_data["ids"]
print(f"  Test probs shape: {all_segs.shape}")

# ------------------------------ Build Submissions ------------------------------
print("\nBuilding submission CSVs...")

sub_rows = []
for k in range(len(TEST_IDS)):
    for ci, defect in enumerate(DEFECTS):
        pr = all_segs[k, ci]  # (H, W)
        thr, mf = best_thrs[defect][1], best_thrs[defect][2]
        pred_bin = (pr >= thr).astype(np.uint8)
        if pred_bin.mean() < mf:
            pred_bin[:] = 0
        rle = rle_encode(pred_bin) if pred_bin.any() else " "
        sub_rows.append({"image_id": TEST_IDS[k], "defect_type": defect, "mask_rle": rle})

sub_df = pd.DataFrame(sub_rows)
sub_df.to_csv("submission_dice_tuned.csv", index=False)

# Prevalence audit
sub_df["is_pos"] = sub_df["mask_rle"].str.strip() != ""
prev = sub_df.groupby("defect_type")["is_pos"].mean()
est  = {"defect_a": 0.19, "defect_b": 0.06, "defect_c": 0.41, "defect_d": 0.35}
print("\nPrevalence Audit:")
for d in DEFECTS:
    print(f"  {d}: Predicted={prev[d]:.3f}  Est.True={est[d]:.2f}")

print(f"\nSaved submission_dice_tuned.csv ({os.path.getsize('submission_dice_tuned.csv')/1e6:.2f} MB)")
print(f"Expected OOF Dice: {oof_total:.4f}")
print("="*80)
print("Upload submission_dice_tuned.csv to Kaggle.")
