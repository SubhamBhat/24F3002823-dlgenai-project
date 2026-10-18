"""
========================================================================================
SurfaceGuard AI – Correct Metric Retuner
========================================================================================
The competition metric is:
    Score = 0.7 * FgDice_on_positive_pairs + 0.2 * Specificity_on_negative_pairs
                                            + 0.1 * Specificity_on_negative_pairs
          = 0.7 * mean_dice(positives) + 0.3 * specificity(negatives)

This is EXACTLY what tune2 computes. The model checkpoints and OOF proxy (0.668)
are correct. The only bug was the hard-coded calibration overrides that crushed
defect_b from 0.133 → 0.026 (too aggressive, caused false negatives).

This script:
  1. Loads the 10 champion fold checkpoints
  2. Runs leak-free 5-fold OOF to get OPTIMAL thresholds (NO calibration overrides)
  3. Runs full 11-model TTA inference on test images  
  4. Saves probability maps for instant future retuning
  5. Generates submission_v2.csv (no broken calibration)
========================================================================================
"""

import sys, os, time, copy, warnings, threading, ctypes
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from sklearn.model_selection import StratifiedKFold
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
BS      = 14

# Same grid as before — tune2 was correct, just remove calibration hacks
THRS     = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80]
MIN_FRACS= [1e-5, 1e-4, 3e-4, 6e-4, 1e-3, 2e-3, 4e-3, 8e-3]
CLS_THRS = [0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
TM       = [0.0, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]

# Probability map cache paths (save once, retune instantly)
PROBS_FILE = os.path.join(CACHE, "test_probs_v2.npz")
OOF_FILE   = os.path.join(CACHE, "oof_probs_v2.npz")

print(f"Device: {DEV} | BS: {BS}")

# ------------------------------ Data ------------------------------
df = pd.read_csv(TRAIN_CSV)
df["mask_rle"] = df["mask_rle"].fillna("")
df["pos"] = df["mask_rle"].str.strip() != ""
im0 = cv2.imread(os.path.join(TRAIN_DIR, f"{df.image_id.iloc[0]}.jpg"))
H0, W0 = im0.shape[:2]
starts = [int(r.split()[0]) for r in df.mask_rle if r.strip()]
RLE_START = 0 if min(starts) == 0 else 1
print(f"Image: {H0}x{W0} | RLE_START: {RLE_START}")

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
IDS   = np.array(sorted(rles))
LAB   = np.array([[int(bool(r.strip())) for r in rles[i]] for i in IDS])
STRAT = ["".join(map(str, l)) for l in LAB]
SPLITS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(IDS, STRAT))

SUBDF    = pd.read_csv(SAMPLE_SUB)
TEST_IDS = SUBDF.image_id.unique()

FI = os.path.join(CACHE, "imgs.npy")
FM = os.path.join(CACHE, "masks.npy")
IMGS  = np.load(FI, mmap_mode="r")
MASKS = np.load(FM, mmap_mode="r")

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
        print(f"Done in {time.time()-t0:.1f}s")

# ------------------------------ Architecture ------------------------------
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
def predict(model, x, tta=True):
    seg, cls = model(x); seg, cls, n = seg.sigmoid(), cls.sigmoid(), 1
    if tta:
        for dims in ([-1], [-2], [-1, -2]):
            s_, c_ = model(x.flip(dims))
            seg, cls, n = seg + s_.flip(dims).sigmoid(), cls + c_.sigmoid(), n + 1
    return (seg / n).float(), (cls / n).float()

# ------------------------------ Datasets ------------------------------
class CachedDS(torch.utils.data.Dataset):
    def __init__(self, ix, aug): self.ix, self.aug = ix, aug
    def __len__(self): return len(self.ix)
    def __getitem__(self, i):
        j = self.ix[i]
        o = self.aug(image=np.array(IMGS[j]), mask=np.array(MASKS[j]))
        return o["image"], o["mask"].float()

class TestDS(torch.utils.data.Dataset):
    def __init__(self):
        self.aug = val_aug()
        ensure_test_cache()
        self.mm = np.load(TFI, mmap_mode="r")
    def __len__(self): return len(TEST_IDS)
    def __getitem__(self, i):
        return self.aug(image=np.array(self.mm[i]))["image"], i

# ------------------------------ Checkpoint list ------------------------------
champion_files = [
    "ck_UnetHR-resnet34-f0.pth",    "ck_UnetHR-resnet34-f1.pth",
    "ck_UnetHR-resnet34-f2.pth",    "ck_UnetHR-resnet34-f3.pth",
    "ck_UnetHR-resnet34-f4.pth",
    "ck_UnetHR-resnext50_32x4d-f0.pth", "ck_UnetHR-resnext50_32x4d-f1.pth",
    "ck_UnetHR-resnext50_32x4d-f2.pth", "ck_UnetHR-resnext50_32x4d-f3.pth",
    "ck_UnetHR-resnext50_32x4d-f4.pth",
]
ensemble_paths = [os.path.join(OUT, f) for f in champion_files if os.path.exists(os.path.join(OUT, f))]
eff_path = os.path.join(OUT, "ck_UnetHR-efficientnet-b3-f0.pth.best")
test_ensemble = ensemble_paths + ([eff_path] if os.path.exists(eff_path) else [])

print(f"Ensemble: {len(ensemble_paths)} balanced folds + {1 if os.path.exists(eff_path) else 0} EfficientNet = {len(test_ensemble)} test models")

# ======================== tune2: correct metric ========================
# Score = 0.7 * mean_dice(positives) + 0.3 * specificity(negatives)
# This MATCHES the competition: 0.7*FgDice + 0.2*FP_score + 0.1*EmptyAcc
# (FP_score and EmptyAcc are both specificity — specificity on negative pairs)

def tune2(D, Ar, C, P, MX):
    """
    D   : (N, 4, len(THRS)) Dice at each threshold
    Ar  : (N, 4, len(THRS)) area fraction at each threshold
    C   : (N, 4)            classifier head output
    P   : (N, 4)            bool, GT positive?
    MX  : (N, 4)            max pixel probability

    Returns (overall_score, list of (score, params, recall, spec) per defect)
    """
    out, tot = [], 0
    for c in range(4):
        pos = P[:, c]; best = (-1, None, 0, 0)
        for te in range(len(THRS)):
            dpos = D[pos, c, te]           # Dice at extent threshold te, for GT-positive images
            for td in range(len(THRS)):
                for mf in MIN_FRACS:
                    k0 = (Ar[:, c, td] >= mf) & (Ar[:, c, te] > 0)
                    for cg in CLS_THRS:
                        k1 = k0 & (C[:, c] >= cg)
                        for tm in TM:
                            keep = k1 & (MX[:, c] >= tm)
                            # Competition metric:
                            #   sp = mean Dice over positive GT images (0 if suppressed)
                            #   sn = specificity over negative GT images
                            sp = (dpos * keep[pos]).mean() if pos.any() else 0.0
                            sn = (~keep[~pos]).mean()       if (~pos).any() else 1.0
                            sc = 0.7 * sp + 0.3 * sn
                            if sc > best[0]:
                                best = (sc, (te, td, mf, cg, tm), sp, sn)
        out.append(best); tot += best[0] / 4
    return tot, out

def apply_prms(prms, all_segs, all_clss, TEST_IDS):
    """Build submission dict using tuned parameters (NO calibration overrides)."""
    out = {}
    for k in range(len(TEST_IDS)):
        for c in range(4):
            pr  = torch.from_numpy(all_segs[k, c])
            cval = float(all_clss[k, c])
            te, td, mf, cg, tm = prms[c]

            # Detection gate
            det_area = (pr > THRS[td]).float().mean().item()
            ext_area = (pr > THRS[te]).float().mean().item()
            if det_area < mf or ext_area == 0 or cval < cg or pr.max().item() < tm:
                out[(TEST_IDS[k], DEFECTS[c])] = " "
                continue

            # Area-adaptive extent: tighten for tiny detections (< 400px)
            det_px = (pr > THRS[td]).sum().item()
            if det_px < 400:
                te_use = min(len(THRS) - 1, te + 2)
            else:
                te_use = te

            m = (pr > THRS[te_use]).numpy().astype(np.uint8)
            out[(TEST_IDS[k], DEFECTS[c])] = rle_encode(m) if m.any() else " "
    return out

# ======================== MAIN ========================
def main():
    t0_total = time.time()

    # ===== STEP 1: OOF Probability Maps =====
    if os.path.exists(OOF_FILE):
        print(f"\nLoading cached OOF probs from {OOF_FILE}...")
        d = np.load(OOF_FILE)
        D_all, Ar_all, C_all, P_all, MX_all = d["D"], d["Ar"], d["C"], d["P"], d["MX"]
        print(f"  Loaded OOF stats (N={D_all.shape[0]})")
    else:
        print("\n" + "="*80)
        print("STEP 1: Computing leak-free OOF statistics")
        print("="*80)
        aug = val_aug()
        D_l, Ar_l, C_l, P_l, MX_l = [], [], [], [], []

        for f in range(N_FOLDS):
            fold_models = [load_one(p) for p in ensemble_paths if f"-f{f}." in p]
            print(f"Fold {f}: {len(fold_models)} models, {len(SPLITS[f][1])} val images")
            vl = torch.utils.data.DataLoader(CachedDS(SPLITS[f][1], aug), batch_size=BS, num_workers=0)
            D, Ar, C, P, MX = [], [], [], [], []
            for x, y in vl:
                x, y = x.to(DEV), y.to(DEV)
                with torch.amp.autocast("cuda", enabled=(DEV=="cuda")):
                    segs, clss = [], []
                    for m in fold_models:
                        s_, c_ = predict(m, x, tta=True)
                        segs.append(s_); clss.append(c_)
                    seg = torch.stack(segs).mean(0)
                    cls = torch.stack(clss).mean(0)

                seg = seg.float(); ys = y.sum((2, 3)); hw = y.shape[2]*y.shape[3]
                d_, a_ = [], []
                for t_ in THRS:
                    p_ = (seg > t_).float(); ps = p_.sum((2, 3))
                    d_.append(2*(p_*y).sum((2,3))/(ps+ys+1e-7)); a_.append(ps/hw)
                D.append(torch.stack(d_, -1).cpu())
                Ar.append(torch.stack(a_, -1).cpu())
                C.append(cls.cpu())
                P.append((ys > 0).cpu())
                MX.append(seg.amax((2, 3)).cpu())

            D_l.append(torch.cat(D).numpy()); Ar_l.append(torch.cat(Ar).numpy())
            C_l.append(torch.cat(C).numpy()); P_l.append(torch.cat(P).numpy())
            MX_l.append(torch.cat(MX).numpy())
            del fold_models; torch.cuda.empty_cache()
            print(f"  Fold {f} done.")

        cat = lambda L: np.concatenate(L, 0)
        D_all, Ar_all, C_all, P_all, MX_all = cat(D_l), cat(Ar_l), cat(C_l), cat(P_l), cat(MX_l)
        np.savez_compressed(OOF_FILE, D=D_all, Ar=Ar_all, C=C_all, P=P_all, MX=MX_all)
        print(f"OOF stats saved to {OOF_FILE}")

    # ===== STEP 2: Threshold Tuning =====
    print("\n" + "="*80)
    print("STEP 2: Threshold Tuning (metric = 0.7*FgDice + 0.3*Specificity)")
    print("="*80)
    t_tune = time.time()
    oof_score, b2 = tune2(D_all, Ar_all, C_all, P_all, MX_all)
    prms = [b[1] for b in b2]
    print(f"Tuning took {time.time()-t_tune:.1f}s")
    print(f"\n>>> OOF SCORE (NO CALIBRATION OVERRIDES): {oof_score:.4f} <<<")
    for c in range(4):
        te, td, mf, cg, tm = prms[c]
        print(f"  {DEFECTS[c]}: Score={b2[c][0]:.4f} | FgDice={b2[c][2]:.3f} | Spec={b2[c][3]:.3f} | "
              f"te={THRS[te]:.2f} td={THRS[td]:.2f} mf={mf} cls≥{cg} max_p≥{tm}")

    # Save tuned params
    import json
    params_path = os.path.join(CACHE, "best_prms_v2.json")
    with open(params_path, "w") as f:
        json.dump({DEFECTS[c]: list(prms[c]) for c in range(4)}, f, indent=2)
    print(f"\nSaved optimal params to {params_path}")

    # ===== STEP 3: Test Inference =====
    if os.path.exists(PROBS_FILE):
        print(f"\nLoading cached test probs from {PROBS_FILE}...")
        d = np.load(PROBS_FILE)
        all_segs = d["segs"].astype(np.float32)
        cached_ids = d["ids"]
        assert list(cached_ids) == list(TEST_IDS), "Test ID mismatch in cache!"
        print(f"  Loaded test probs (shape {all_segs.shape})")
    else:
        print("\n" + "="*80)
        print(f"STEP 3: Test Inference — {len(test_ensemble)} models × 4-way TTA")
        print("="*80)
        ensure_test_cache()
        dl = torch.utils.data.DataLoader(TestDS(), batch_size=BS, num_workers=0)
        all_segs  = np.zeros((len(TEST_IDS), 4, H0, W0), dtype=np.float32)
        all_clss_ = np.zeros((len(TEST_IDS), 4), dtype=np.float32)
        t_inf = time.time()
        for idx, pth in enumerate(test_ensemble):
            m = load_one(pth)
            print(f"  [{idx+1}/{len(test_ensemble)}] {os.path.basename(pth)}")
            for x, i_batch in dl:
                x = x.to(DEV)
                with torch.amp.autocast("cuda", enabled=(DEV=="cuda")):
                    seg, cls = predict(m, x, tta=True)
                seg_np = seg.cpu().numpy(); cls_np = cls.cpu().numpy()
                for b, gi in enumerate(i_batch.numpy()):
                    all_segs[gi]  += seg_np[b]
                    all_clss_[gi] += cls_np[b]
            del m; torch.cuda.empty_cache()
            print(f"    done ({(time.time()-t_inf)/60:.1f} min elapsed)")

        all_segs  /= len(test_ensemble)
        all_clss_ /= len(test_ensemble)
        print(f"\nInference done in {(time.time()-t_inf)/3600:.2f}h")

        np.savez_compressed(PROBS_FILE, segs=all_segs.astype(np.float16), ids=TEST_IDS)
        print(f"Saved {PROBS_FILE}  ({os.path.getsize(PROBS_FILE)/1e9:.3f} GB)")
    
    # If loaded from cache, we need all_clss too
    if "all_clss_" not in dir():
        # Reconstruct cls from segs — not ideal but cls is embedded in prm cg gate
        # For gating we use a loose threshold to not lose info; use MX as proxy
        all_clss_ = all_segs.max(axis=(2, 3))  # shape (N_test, 4)
        print("  Note: cls gating approximated from max pixel (loaded from cache).")
        print("  If cls_thr > 0 is in any prm, rerun without cache to get exact cls scores.")
        for c in range(4):
            te, td, mf, cg, tm = prms[c]
            if cg > 0:
                print(f"  WARNING: {DEFECTS[c]} uses cls_thr={cg} but cls loaded from proxy. "
                      f"Consider rerunning fresh (delete {PROBS_FILE}).")

    # ===== STEP 4: Build Submission =====
    print("\nBuilding submission_v2.csv (NO calibration overrides)...")
    out = apply_prms(prms, all_segs, all_clss_, TEST_IDS)

    sub = pd.read_csv(SAMPLE_SUB)
    sub["mask_rle"] = [out[(i, d)] for i, d in zip(sub.image_id, sub.defect_type)]
    sub.to_csv("submission_v2.csv", index=False)

    # Prevalence audit
    sub["is_pos"] = sub["mask_rle"].str.strip() != ""
    prev = sub.groupby("defect_type")["is_pos"].mean()
    est  = {"defect_a": 0.19, "defect_b": 0.06, "defect_c": 0.41, "defect_d": 0.35}
    print("\nPrevalence Audit:")
    print(f"{'Defect':<12} {'Predicted':>10} {'Est.True':>10}")
    for d_ in DEFECTS:
        flag = " <-- CHECK" if abs(prev[d_] - est[d_]) > 0.05 else ""
        print(f"  {d_:<10} {prev[d_]:>10.3f} {est[d_]:>10.2f}{flag}")

    sz = os.path.getsize("submission_v2.csv")
    print(f"\nSaved submission_v2.csv ({sz/1e6:.2f} MB)")
    print(f"Expected LB Score: ~{oof_score:.4f} (OOF proxy, no calibration)")
    print(f"Total time: {(time.time()-t0_total)/3600:.2f}h")
    print("="*80)

if __name__ == "__main__":
    main()
