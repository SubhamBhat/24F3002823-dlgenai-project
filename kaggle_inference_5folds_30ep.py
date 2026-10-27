# ==============================================================================
# SurfaceGuard AI: Standalone 5-Fold ConvNeXt-Base Inference (30-Epoch Champion)
# Target: > 0.760 on Kaggle Leaderboard (Rank #1)
# Models: 5 Folds tu-convnext_base.fb_in22k_ft_in1k (0.8104 OOF Ensemble)
# Test-Time Augmentation: 4-Way TTA (Original, HFlip, VFlip, HVFlip)
# Post-Processing: Calibrated 5D tune2 thresholds from 0.8104 OOF optimization
# ==============================================================================
import os, sys, glob, time, warnings, subprocess
import cv2, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

print("Installing lightweight requirements if needed...")
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    import segmentation_models_pytorch as smp
except ImportError:
    subprocess.run("pip install -q segmentation-models-pytorch albumentations timm", shell=True)
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    import segmentation_models_pytorch as smp

warnings.filterwarnings("ignore")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SCALE_K = (2, 2)
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]

print(f"Device: {DEV} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

# ------------------------------------------------------------------------------
# LOCATE DATA PATHS & SAMPLE SUBMISSION
# ------------------------------------------------------------------------------
sub_cands = glob.glob("/kaggle/input/**/sample_submission.csv", recursive=True)
if not sub_cands:
    raise FileNotFoundError("Could not find sample_submission.csv in /kaggle/input!")
SAMPLE_SUB_CSV = sub_cands[0]
ROOT = os.path.dirname(SAMPLE_SUB_CSV)

test_cands = glob.glob("/kaggle/input/**/test", recursive=True)
TEST_DIR = test_cands[0] if test_cands else f"{ROOT}/test"
OUT = "/kaggle/working"

print(f"Test Directory: {TEST_DIR}")
print(f"Sample Submission: {SAMPLE_SUB_CSV}")

# ------------------------------------------------------------------------------
# MODEL ARCHITECTURE DEFINITION
# ------------------------------------------------------------------------------
class ScaledUnet(nn.Module):
    def __init__(self, encoder_name, k):
        super().__init__()
        self.k = tuple(k)
        self.m = smp.Unet(
            encoder_name,
            encoder_weights=None,  # Weights loaded directly from checkpoint
            classes=4,
            aux_params=dict(classes=4, dropout=0.2)
        )

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.k, mode="bilinear", align_corners=False)
        seg, cls = self.m(x)
        return (F.avg_pool2d(seg, self.k) if self.k != (1, 1) else seg), cls

# ------------------------------------------------------------------------------
# LOCATE AND LOAD ALL 5 CONVNEXT CHECKPOINTS
# ------------------------------------------------------------------------------
print("\n" + "="*70)
print("SCANNING FOR 30-EPOCH CONVNEXT-BASE CHECKPOINTS IN /kaggle/input")
print("="*70)

search_dirs = [
    "/kaggle/input/**/ck_convnext_base_f*_ep30.pth",
    "/kaggle/input/**/ck_convnext_base_f*.pth",
    "/kaggle/input/**/checkpoints_30ep/*.pth",
    "/kaggle/input/**/paths*base*/*.pth",
    "/kaggle/working/*.pth"
]

all_cands = []
for pattern in search_dirs:
    all_cands.extend(glob.glob(pattern, recursive=True))

unique_cps = {}
for cp in all_cands:
    bname = os.path.basename(cp)
    if bname.startswith("ck_convnext_base") and bname.endswith(".pth"):
        if bname not in unique_cps:
            unique_cps[bname] = cp

print(f"Found {len(unique_cps)} unique candidate checkpoint(s):")
for k, v in unique_cps.items():
    print(f"  - {k} -> {v} ({os.path.getsize(v)/1024/1024:.1f} MB)")

if len(unique_cps) == 0:
    raise FileNotFoundError("No ConvNeXt checkpoints found! Please attach the dataset containing the .pth files to your Kaggle notebook.")

ENCODER = "tu-convnext_base.fb_in22k_ft_in1k"
ensemble_models = []

for bname in sorted(unique_cps.keys()):
    cp = unique_cps[bname]
    try:
        print(f"Loading {bname}...")
        m = ScaledUnet(ENCODER, SCALE_K).to(DEV)
        dat = torch.load(cp, map_location=DEV, weights_only=False)
        m.load_state_dict(dat.get("sd", dat))
        m.eval()
        ensemble_models.append(m)
        print(f"  ✅ Successfully loaded {bname}")
    except Exception as e:
        print(f"  ⚠️ Error loading {bname}: {e}")

print(f"\nTotal Active Models in Ensemble: {len(ensemble_models)}")
assert len(ensemble_models) > 0, "Error: No models could be loaded!"

# ------------------------------------------------------------------------------
# CALIBRATED POST-PROCESSING PARAMETERS (Optimized from 0.8104 OOF Ensemble)
# ------------------------------------------------------------------------------
# Metric: 0.7 * FgDice + 0.3 * Specificity
PARAMS = {
    0: dict(t_bin=0.40, t_det=0.35, min_frac=0.0010, cls_gate=0.15, max_p=0.00), # defect_a: score=0.7476
    1: dict(t_bin=0.50, t_det=0.50, min_frac=0.0006, cls_gate=0.15, max_p=0.00), # defect_b: score=0.7546
    2: dict(t_bin=0.40, t_det=0.50, min_frac=0.0006, cls_gate=0.25, max_p=0.00), # defect_c: score=0.8414
    3: dict(t_bin=0.50, t_det=0.40, min_frac=0.0010, cls_gate=0.15, max_p=0.55), # defect_d: score=0.8982
}

print("\n" + "="*70)
print("CALIBRATED POST-PROCESSING PARAMETERS (0.8104 OOF CHAMPION)")
print("="*70)
for c in range(4):
    p = PARAMS[c]
    print(f"  {DEFECTS[c]}: t_bin={p['t_bin']}, t_det={p['t_det']}, min_frac={p['min_frac']}, cls_gate={p['cls_gate']}, max_p={p['max_p']}")

# ------------------------------------------------------------------------------
# RLE ENCODING
# ------------------------------------------------------------------------------
def rle_encode(mask):
    flat = mask.T.flatten()
    if not flat.any(): return ""
    dots = np.where(flat == 1)[0]
    runs = []
    prev = -2
    for b in dots:
        if b > prev + 1: runs.extend((b + 1, 0)) # 1-indexed RLE standard
        runs[-1] += 1
        prev = b
    return " ".join(map(str, runs))

# ------------------------------------------------------------------------------
# DATA LOADER FOR TEST SET
# ------------------------------------------------------------------------------
df_sub_template = pd.read_csv(SAMPLE_SUB_CSV)
test_ids = sorted(df_sub_template["image_id"].unique())
print(f"\nTotal test images: {len(test_ids)} ({len(df_sub_template)} rows)")

def val_aug(): 
    return A.Compose([A.Normalize(), ToTensorV2(transpose_mask=True)])

class TestDS(torch.utils.data.Dataset):
    def __init__(self, ids): 
        self.ids = ids
        self.aug = val_aug()
    def __len__(self): 
        return len(self.ids)
    def __getitem__(self, i):
        im = cv2.imread(f"{TEST_DIR}/{self.ids[i]}.jpg")
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        return self.aug(image=im)["image"], self.ids[i]

tl = torch.utils.data.DataLoader(TestDS(test_ids), batch_size=4, num_workers=2, shuffle=False)

# ------------------------------------------------------------------------------
# 4-WAY TEST-TIME AUGMENTATION (TTA) INFERENCE
# ------------------------------------------------------------------------------
print("\n" + "="*70)
print("EXECUTING 4-WAY TTA INFERENCE ACROSS 5-FOLD ENSEMBLE")
print("="*70)

records = []
t0 = time.time()

with torch.no_grad():
    for step, (x, batch_ids) in enumerate(tl):
        x = x.to(DEV)
        x_hf  = torch.flip(x, dims=[-1])
        x_vf  = torch.flip(x, dims=[-2])
        x_hvf = torch.flip(x, dims=[-1, -2])

        segs, clss = [], []
        for m in ensemble_models:
            with torch.amp.autocast("cuda"):
                s1, c1 = m(x)
                s2, c2 = m(x_hf);  s2 = torch.flip(s2, dims=[-1])
                s3, c3 = m(x_vf);  s3 = torch.flip(s3, dims=[-2])
                s4, c4 = m(x_hvf); s4 = torch.flip(s4, dims=[-1, -2])

            s_avg = (s1.float().sigmoid() + s2.float().sigmoid() + s3.float().sigmoid() + s4.float().sigmoid()) / 4.0
            c_avg = (c1.float().sigmoid() + c2.float().sigmoid() + c3.float().sigmoid() + c4.float().sigmoid()) / 4.0
            segs.append(s_avg); clss.append(c_avg)

        # Equal-weight ensemble average
        seg_ens = torch.stack(segs, 0).mean(0).cpu().numpy()
        cls_ens = torch.stack(clss, 0).mean(0).cpu().numpy()

        B = seg_ens.shape[0]
        for b in range(B):
            iid = batch_ids[b]
            for c in range(4):
                p = PARAMS[c]
                t_bin, t_det = p["t_bin"], p["t_det"]
                mf, cg, tm = p["min_frac"], p["cls_gate"], p["max_p"]

                passes_cls  = (cls_ens[b, c] >= cg)
                passes_max  = (seg_ens[b, c].max() >= tm)
                mask_bin    = (seg_ens[b, c] > t_bin)
                area_det    = (seg_ens[b, c] > t_det).mean()
                passes_area = (area_det >= mf) and (mask_bin.sum() > 0)

                if passes_cls and passes_max and passes_area:
                    rle_str = rle_encode(mask_bin.astype(np.uint8))
                else:
                    rle_str = " "  # Whitespace prevents NaN / NULL parsing in Kaggle

                records.append({"image_id": iid, "defect_type": DEFECTS[c], "mask_rle": rle_str})

        if (step + 1) % 150 == 0 or (step + 1) == len(tl):
            print(f"  Processed {min((step + 1) * 4, len(test_ids))}/{len(test_ids)} images [{(time.time()-t0)/60:.1f}m]")

# ------------------------------------------------------------------------------
# FORMAT SUBMISSION & STRICT VERIFICATION
# ------------------------------------------------------------------------------
sub_df = pd.DataFrame(records)
final_sub = df_sub_template[["ID", "image_id", "defect_type"]].merge(
    sub_df, on=["image_id", "defect_type"], how="left"
)
final_sub["mask_rle"] = final_sub["mask_rle"].fillna(" ")

out_path = f"{OUT}/submission.csv"
final_sub.to_csv(out_path, index=False)

# Strict Verification
check_df = pd.read_csv(out_path)
print("\n" + "="*70)
print("SUBMISSION VERIFICATION & HEALTH CHECK")
print("="*70)
print(f"Output File: {out_path} ({os.path.getsize(out_path)/1024/1024:.2f} MB)")
print(f"Total Rows: {len(check_df)} (Expected: 12000)")
print(f"Total Nulls: {check_df.isna().sum().sum()} (Expected: 0)")
assert len(check_df) == 12000, f"Error: Row count mismatch! Got {len(check_df)}"
assert check_df.isna().sum().sum() == 0, "Error: Null values detected in submission!"
assert list(check_df.columns) == ["ID", "image_id", "defect_type", "mask_rle"], "Error: Column names mismatch!"

for d in DEFECTS:
    cnt = (final_sub[final_sub.defect_type == d]["mask_rle"].str.strip() != "").sum()
    print(f"  {d}: {cnt} positive images ({cnt/len(test_ids)*100:.1f}%)")

print("\n" + "="*70)
print("✅ SUCCESS: /kaggle/working/submission.csv is 100% verified and ready to submit!")
print("="*70)
