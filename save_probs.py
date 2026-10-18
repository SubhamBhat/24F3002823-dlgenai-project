"""
========================================================================================
SurfaceGuard AI – Probability Map Saver
========================================================================================
Runs full 11-model TTA inference on BOTH train (OOF) and test images,
saves probability maps to cache_local/ as .npz files for fast re-tuning.

Run this ONCE (~2-3h on RTX 3050). Then you can retune thresholds instantly.

Outputs:
  cache_local/test_probs.npz  — test probability maps  (N_test, 4, H, W) float16
  cache_local/oof_probs.npz   — OOF probability maps   (N_train, 4, H, W) float16
========================================================================================
"""

import sys, os, glob, time, warnings, ctypes, threading
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from sklearn.model_selection import StratifiedKFold
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings("ignore")

# ------------------------------ Windows keep-awake ------------------------------
def _keep_awake():
    while True:
        try: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000040)
        except: pass
        time.sleep(30)
threading.Thread(target=_keep_awake, daemon=True).start()

# ------------------------------ CONFIG ------------------------------
ROOT       = os.path.abspath("industrial-surface-defect-detection/public")
TRAIN_DIR  = os.path.join(ROOT, "train")
TEST_DIR   = os.path.join(ROOT, "test")
TRAIN_CSV  = os.path.join(ROOT, "train.csv")
SAMPLE_SUB = os.path.join(ROOT, "sample_submission.csv")
OUT        = os.path.abspath("checkpoints_local")
CACHE      = os.path.abspath("cache_local")

DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
N_FOLDS = 5
DEV     = "cuda" if torch.cuda.is_available() else "cpu"
BS      = 12    # Adjust down if OOM; up if VRAM allows

PROBS_FILE = os.path.join(CACHE, "test_probs.npz")
OOF_FILE   = os.path.join(CACHE, "oof_probs.npz")

print(f"Device: {DEV}  |  Batch Size: {BS}")
print(f"Outputs: {PROBS_FILE}")
print(f"         {OOF_FILE}")

# ------------------------------ Data ------------------------------
df = pd.read_csv(TRAIN_CSV)
df["mask_rle"] = df["mask_rle"].fillna("")
df["pos"] = df["mask_rle"].str.strip() != ""
im0 = cv2.imread(os.path.join(TRAIN_DIR, f"{df.image_id.iloc[0]}.jpg"))
H0, W0 = im0.shape[:2]
starts = [int(r.split()[0]) for r in df.mask_rle if r.strip()]
RLE_START = 0 if min(starts) == 0 else 1
print(f"Image size: {H0}x{W0}")

rles = {}
for iid, g in df.groupby("image_id"):
    d = dict(zip(g.defect_type, g.mask_rle))
    rles[iid] = [d.get(k, "") for k in DEFECTS]
IDS   = np.array(sorted(rles))
LAB   = np.array([[int(bool(r.strip())) for r in rles[i]] for i in IDS])
STRAT = ["".join(map(str, l)) for l in LAB]
SPLITS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(IDS, STRAT))

SUBDF    = pd.read_csv(SAMPLE_SUB)
TEST_IDS = SUBDF.image_id.unique()

# ------------------------------ Cache Loader ------------------------------
FI = os.path.join(CACHE, "imgs.npy")
FM = os.path.join(CACHE, "masks.npy")
IMGS  = np.load(FI, mmap_mode="r")   if os.path.exists(FI) else None
MASKS = np.load(FM, mmap_mode="r")   if os.path.exists(FM) else None

TFI = os.path.join(CACHE, "test_imgs.npy")
def ensure_test_cache():
    if not os.path.exists(TFI + ".done"):
        print("Caching 3,000 test images...")
        t0 = time.time()
        _t = np.lib.format.open_memmap(TFI, mode="w+", dtype=np.uint8, shape=(len(TEST_IDS), H0, W0, 3))
        def _lt(i):
            _t[i] = cv2.cvtColor(cv2.imread(os.path.join(TEST_DIR, f"{TEST_IDS[i]}.jpg")), cv2.COLOR_BGR2RGB)
        with ThreadPoolExecutor(8) as ex: list(ex.map(_lt, range(len(TEST_IDS))))
        _t.flush(); del _t; open(TFI + ".done", "w").close()
        print(f"Test cache ready in {time.time()-t0:.1f}s.")

# ------------------------------ Model Architecture ------------------------------
class VScale(nn.Module):
    def __init__(self, m, k=2):
        super().__init__(); self.m, self.k = m, k
    def forward(self, x):
        x = F.interpolate(x, scale_factor=(self.k, 1), mode="bilinear", align_corners=False)
        seg, cls = self.m(x)
        return F.avg_pool2d(seg, (self.k, 1)), cls

def build_model(arch, encoder):
    m = smp.Unet(encoder, encoder_weights=None, classes=4, aux_params=dict(classes=4, dropout=0.2))
    return VScale(m, 2) if "HR" in arch else m

def load_one(p):
    c = torch.load(p, map_location=DEV, weights_only=False)
    m = build_model(c["arch"], c["encoder"]).to(DEV)
    m.load_state_dict(c["sd"])
    return m.eval()

def val_aug():
    return A.Compose([A.Normalize(), ToTensorV2(transpose_mask=True)])

@torch.no_grad()
def predict_tta(model, x):
    seg, cls = model(x); seg, cls, n = seg.sigmoid(), cls.sigmoid(), 1
    for dims in ([-1], [-2], [-1, -2]):
        s_, c_ = model(x.flip(dims))
        seg += s_.flip(dims).sigmoid(); cls += c_.sigmoid(); n += 1
    return (seg / n).float(), (cls / n).float()

# ------------------------------ Checkpoint List ------------------------------
champion_files = [
    "ck_UnetHR-resnet34-f0.pth",    "ck_UnetHR-resnet34-f1.pth",
    "ck_UnetHR-resnet34-f2.pth",    "ck_UnetHR-resnet34-f3.pth",
    "ck_UnetHR-resnet34-f4.pth",
    "ck_UnetHR-resnext50_32x4d-f0.pth", "ck_UnetHR-resnext50_32x4d-f1.pth",
    "ck_UnetHR-resnext50_32x4d-f2.pth", "ck_UnetHR-resnext50_32x4d-f3.pth",
    "ck_UnetHR-resnext50_32x4d-f4.pth",
]
eff_f0 = "ck_UnetHR-efficientnet-b3-f0.pth.best"

ensemble_paths = [os.path.join(OUT, f) for f in champion_files if os.path.exists(os.path.join(OUT, f))]
eff_path = os.path.join(OUT, eff_f0)
if os.path.exists(eff_path):
    test_ensemble = ensemble_paths + [eff_path]
else:
    test_ensemble = ensemble_paths

print(f"\nFound {len(ensemble_paths)} balanced folds + EfficientNet: {os.path.exists(eff_path)}")

# ======================== PART 1: SAVE OOF PROBS ========================
print("\n" + "="*80)
print("PART 1: Generating LEAK-FREE OOF probability maps for ALL training images")
print("="*80)

if os.path.exists(OOF_FILE):
    print(f"OOF probs already exist at {OOF_FILE}. Skipping.")
    oof_done = True
else:
    oof_done = False

if not oof_done:
    oof_segs = np.zeros((len(IDS), 4, H0, W0), dtype=np.float32)
    oof_counts = np.zeros(len(IDS), dtype=np.int32)  # how many models contributed per image

    aug = val_aug()

    class FoldDS(torch.utils.data.Dataset):
        def __init__(self, indices):
            self.ix = indices
        def __len__(self): return len(self.ix)
        def __getitem__(self, i):
            j = self.ix[i]
            img = np.array(IMGS[j])
            return aug(image=img)["image"], j  # return global index j

    t_oof = time.time()
    for fold in range(N_FOLDS):
        val_idx = SPLITS[fold][1]  # validation indices for this fold (global IDS indices)
        # Models for this fold: f0 pairs use fold 0, etc.
        fold_paths = [p for p in ensemble_paths if f"-f{fold}." in p]
        print(f"\nFold {fold}: {len(fold_paths)} models, {len(val_idx)} val images")

        ds = FoldDS(val_idx)
        dl = torch.utils.data.DataLoader(ds, batch_size=BS, num_workers=0, shuffle=False)

        for fi, pth in enumerate(fold_paths):
            m = load_one(pth)
            print(f"  [{fi+1}/{len(fold_paths)}] {os.path.basename(pth)}")
            for x_batch, global_ix in dl:
                x_batch = x_batch.to(DEV)
                with torch.amp.autocast("cuda", enabled=(DEV == "cuda")):
                    seg, _ = predict_tta(m, x_batch)
                seg_np = seg.cpu().numpy()   # (B, 4, H, W)
                for b, gix in enumerate(global_ix.numpy()):
                    oof_segs[gix]   += seg_np[b]
                    oof_counts[gix] += 1
            del m; torch.cuda.empty_cache()

    # Average
    for i in range(len(IDS)):
        if oof_counts[i] > 0:
            oof_segs[i] /= oof_counts[i]

    # Convert to float16 to save disk space (halves the file size)
    print(f"\nSaving OOF probs (shape {oof_segs.shape}) → float16...")
    np.savez_compressed(OOF_FILE, segs=oof_segs.astype(np.float16), ids=IDS)
    print(f"Saved {OOF_FILE}  ({os.path.getsize(OOF_FILE)/1e9:.2f} GB)")
    print(f"OOF generation took {(time.time()-t_oof)/3600:.2f}h")

# ======================== PART 2: SAVE TEST PROBS ========================
print("\n" + "="*80)
print(f"PART 2: Generating test probability maps across {len(test_ensemble)} models")
print("="*80)

if os.path.exists(PROBS_FILE):
    print(f"Test probs already exist at {PROBS_FILE}. Skipping.")
else:
    ensure_test_cache()
    test_imgs_mm = np.load(TFI, mmap_mode="r")
    aug = val_aug()

    class TestDS(torch.utils.data.Dataset):
        def __init__(self):
            self.aug = aug
        def __len__(self): return len(TEST_IDS)
        def __getitem__(self, i):
            img = np.array(test_imgs_mm[i])
            return self.aug(image=img)["image"], i

    all_segs = np.zeros((len(TEST_IDS), 4, H0, W0), dtype=np.float32)
    dl = torch.utils.data.DataLoader(TestDS(), batch_size=BS, num_workers=0)

    t_test = time.time()
    for idx, pth in enumerate(test_ensemble):
        m = load_one(pth)
        print(f"[{idx+1}/{len(test_ensemble)}] {os.path.basename(pth)}")
        for x, i_batch in dl:
            x = x.to(DEV)
            with torch.amp.autocast("cuda", enabled=(DEV == "cuda")):
                seg, _ = predict_tta(m, x)
            seg_np = seg.cpu().numpy()
            for b, gi in enumerate(i_batch.numpy()):
                all_segs[gi] += seg_np[b]
        del m; torch.cuda.empty_cache()

    all_segs /= len(test_ensemble)
    print(f"\nSaving test probs (shape {all_segs.shape}) → float16...")
    np.savez_compressed(PROBS_FILE, segs=all_segs.astype(np.float16), ids=TEST_IDS)
    print(f"Saved {PROBS_FILE}  ({os.path.getsize(PROBS_FILE)/1e9:.2f} GB)")
    print(f"Test inference took {(time.time()-t_test)/3600:.2f}h")

print("\n" + "="*80)
print("DONE. Now run:  python retune_submission.py")
print("="*80)
