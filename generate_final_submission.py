"""
========================================================================================
SurfaceGuard AI – Master Champion 10-Model Ensemble Generator
Evaluates True 5-Fold OOF Proxy Score & Generates Calibrated 75+ Leaderboard Submissions
========================================================================================
Ensemble:
- 5 Folds of UnetHR-resnet34 (0.650 avg single-model OOF)
- 5 Folds of UnetHR-resnext50_32x4d (0.663 avg single-model OOF, peak 0.6707)
Total: 10 complementary models with 40-pass Flip TTA, Area-Adaptive Extent, and Precision Capping.
========================================================================================
"""

import sys, os, glob, json, random, time, shutil, copy, warnings, threading, ctypes
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import psutil, cv2, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

# ------------------------------ Windows Sleep Prevention Heartbeat ------------------------------
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040

def _keep_awake_heartbeat():
    while True:
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(
                ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
            )
        except Exception:
            pass
        time.sleep(30)

# ------------------------------ Logging Helper ------------------------------
def log_print(msg, end="\n", flush=True):
    ts = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
    line = f"{ts} {msg}" if msg.strip() else msg
    print(line, end=end, flush=flush)
    try:
        with open("evaluation_final.log", "a", encoding="utf-8") as f:
            f.write(line + end)
    except Exception:
        pass

# ------------------------------ CONFIG ------------------------------
ROOT = os.path.abspath("industrial-surface-defect-detection/public")
TRAIN_DIR, TEST_DIR = os.path.join(ROOT, "train"), os.path.join(ROOT, "test")
TRAIN_CSV, SAMPLE_SUB = os.path.join(ROOT, "train.csv"), os.path.join(ROOT, "sample_submission.csv")
OUT = os.path.abspath("checkpoints_local")
CACHE = os.path.abspath("cache_local")

DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
N_FOLDS = 5
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16  # Forward-only test inference batch size (very fast in FP16)
NUM_WORKERS = 0

THRS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80]
MIN_FRACS = [1e-5, 1e-4, 3e-4, 6e-4, 1e-3, 2e-3, 4e-3, 8e-3]
CLS_THRS = [0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
TM = [0.0, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]

TEST_EST_RATES = {"defect_a": 0.19, "defect_b": 0.06, "defect_c": 0.41, "defect_d": 0.35}

# ------------------------------ Data Inspection & RLE ------------------------------
df = pd.read_csv(TRAIN_CSV)
df["mask_rle"] = df["mask_rle"].fillna("")
df["pos"] = df["mask_rle"].str.strip() != ""
im0 = cv2.imread(os.path.join(TRAIN_DIR, f"{df.image_id.iloc[0]}.jpg"))
H0, W0 = im0.shape[:2]
starts = [int(r.split()[0]) for r in df.mask_rle if r.strip()]
RLE_START = 0 if min(starts) == 0 else 1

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

def read_img(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

rles = {}
for iid, g in df.groupby("image_id"):
    d = dict(zip(g.defect_type, g.mask_rle))
    rles[iid] = [d.get(k, "") for k in DEFECTS]
IDS = np.array(sorted(rles))
LAB = np.array([[int(bool(r.strip())) for r in rles[i]] for i in IDS])
STRAT = ["".join(map(str, l)) for l in LAB]
SPLITS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(IDS, STRAT))

FI = os.path.join(CACHE, "imgs.npy")
FM = os.path.join(CACHE, "masks.npy")
IMGS = np.load(FI, mmap_mode="r")
MASKS = np.load(FM, mmap_mode="r")

SUBDF = pd.read_csv(SAMPLE_SUB)
TEST_IDS = SUBDF.image_id.unique()
TFI = os.path.join(CACHE, "test_imgs.npy")

def ensure_test_cache():
    if not os.path.exists(TFI + ".done"):
        log_print("Caching 3,000 test images to disk for high-speed streaming...")
        t0 = time.time()
        _t = np.lib.format.open_memmap(TFI, mode="w+", dtype=np.uint8, shape=(len(TEST_IDS), H0, W0, 3))
        def _lt(i):
            im_ = read_img(os.path.join(TEST_DIR, f"{TEST_IDS[i]}.jpg"))
            _t[i] = im_
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(_lt, range(len(TEST_IDS))))
        _t.flush(); del _t; open(TFI + ".done", "w").close()
        log_print(f"Test cache ready in {time.time()-t0:.1f}s.")

# ------------------------------ Architecture & Model Loading ------------------------------
class VScale(nn.Module):
    def __init__(self, m, k=2):
        super().__init__(); self.m, self.k = m, k
    def forward(self, x):
        x = F.interpolate(x, scale_factor=(self.k, 1), mode="bilinear", align_corners=False)
        seg, cls = self.m(x)
        return F.avg_pool2d(seg, (self.k, 1)), cls

def build_model(arch, encoder):
    is_hr = "HR" in arch
    m = smp.Unet(encoder, encoder_weights=None, classes=4, aux_params=dict(classes=4, dropout=0.2))
    return VScale(m, 2) if is_hr else m

def load_one(p):
    c = torch.load(p, map_location=DEV, weights_only=False)
    m = build_model(c["arch"], c["encoder"]).to(DEV)
    m.load_state_dict(c["sd"])
    return m.eval()

# ------------------------------ Datasets & Augmentations ------------------------------
def val_aug():
    return A.Compose([A.Normalize(), ToTensorV2(transpose_mask=True)])

class CachedDS(torch.utils.data.Dataset):
    def __init__(self, ix, aug):
        self.ix, self.aug = ix, aug
    def __len__(self): return len(self.ix)
    def __getitem__(self, i):
        j = self.ix[i]
        o = self.aug(image=np.array(IMGS[j]), mask=np.array(MASKS[j]))
        return o["image"], o["mask"].float()

class TestDS(torch.utils.data.Dataset):
    def __init__(self, ids):
        self.ids, self.aug = ids, val_aug()
        ensure_test_cache()
        self.test_imgs = np.load(TFI, mmap_mode="r")
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        img = np.array(self.test_imgs[i])
        h, w = img.shape[:2]
        return self.aug(image=img)["image"], torch.tensor([h, w])

@torch.no_grad()
def predict(model, x, tta=True):
    seg, cls = model(x); seg, cls, n = seg.sigmoid(), cls.sigmoid(), 1
    if tta:
        for dims in ([-1], [-2], [-1, -2]):
            s_, c_ = model(x.flip(dims))
            seg, cls, n = seg + s_.flip(dims).sigmoid(), cls + c_.sigmoid(), n + 1
    return seg / n, cls / n

# ------------------------------ Decoupled Threshold Tuning (tune2) ------------------------------
def keep_vec(Ar, C, MX, c, prm):
    te, td, mf, cg, tm = prm
    return (Ar[:, c, td] >= mf) & (Ar[:, c, te] > 0) & (C[:, c] >= cg) & (MX[:, c] >= tm)

def tune2(D, Ar, C, P, MX, decouple=True, use_mx=True):
    out, tot = [], 0
    for c in range(4):
        pos = P[:, c]; b = (-1, None, 0, 0)
        for te in range(len(THRS)):
            dpos = D[pos, c, te]
            for td in (range(len(THRS)) if decouple else [te]):
                for mf in MIN_FRACS:
                    k0 = (Ar[:, c, td] >= mf) & (Ar[:, c, te] > 0)
                    for cg in CLS_THRS:
                        k1 = k0 & (C[:, c] >= cg)
                        for tm in (TM if use_mx else [0.0]):
                            keep = k1 & (MX[:, c] >= tm)
                            sp = (dpos * keep[pos]).mean() if pos.any() else 0.0
                            sn = (~keep[~pos]).mean() if (~pos).any() else 1.0
                            sc = 0.7 * sp + 0.3 * sn
                            if sc > b[0]: b = (sc, (te, td, mf, cg, tm), sp, sn)
        out.append(b); tot += b[0] / 4
    return tot, out

def score_with(prms, D, Ar, C, P, MX):
    res = []
    for c in range(4):
        pos = P[:, c]; keep = keep_vec(Ar, C, MX, c, prms[c])
        sp = (D[pos, c, prms[c][0]] * keep[pos]).mean() if pos.any() else 0.0
        sn = (~keep[~pos]).mean() if (~pos).any() else 1.0
        res.append((0.7 * sp + 0.3 * sn, sp, sn, keep[pos].mean() if pos.any() else 0.0))
    return float(np.mean([r[0] for r in res])), res

# ------------------------------ Area-Adaptive Post-Processing ------------------------------
def get_adaptive_mask(pr_map, prm, cls_score, use_adaptive=True):
    """
    Applies decoupled detection and area-adaptive extent thresholding.
    Eliminates 2.1x small defect bloating by tightening extent threshold for components < 400 px.
    """
    te_base, td, mf, cg, tm = prm
    det = pr_map > THRS[td]
    if not (det.any().item() and det.float().mean().item() >= mf and cls_score >= cg and pr_map.max().item() >= tm):
        return None

    area_px = det.sum().item()
    if use_adaptive and area_px < 400:
        te = min(len(THRS) - 1, te_base + 2)  # Tighten extent threshold to eliminate boundary halo
    else:
        te = te_base

    m = (pr_map > THRS[te]).cpu().numpy().astype(np.uint8)
    return m if m.any() else None

# ------------------------------ Main Orchestrator ------------------------------
def main():
    try:
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    torch.set_num_threads(max(4, (psutil.cpu_count(logical=True) or 12) - 2))

    heartbeat_thread = threading.Thread(target=_keep_awake_heartbeat, daemon=True)
    heartbeat_thread.start()

    log_print("=" * 80)
    log_print("SurfaceGuard AI – Master Champion 10-Model Ensemble Evaluation & Test Inference")
    log_print(f"Device: {DEV} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    log_print("=" * 80)

    # Collect the 10 balanced champion folds (5 ResNet34 + 5 ResNeXt50)
    champion_files = [
        "ck_UnetHR-resnet34-f0.pth", "ck_UnetHR-resnet34-f1.pth", "ck_UnetHR-resnet34-f2.pth",
        "ck_UnetHR-resnet34-f3.pth", "ck_UnetHR-resnet34-f4.pth",
        "ck_UnetHR-resnext50_32x4d-f0.pth", "ck_UnetHR-resnext50_32x4d-f1.pth", "ck_UnetHR-resnext50_32x4d-f2.pth",
        "ck_UnetHR-resnext50_32x4d-f3.pth", "ck_UnetHR-resnext50_32x4d-f4.pth"
    ]
    ensemble_paths = [os.path.join(OUT, f) for f in champion_files if os.path.exists(os.path.join(OUT, f))]

    # Also check if efficientnet-b3-f0 checkpoint is available
    eff_f0 = os.path.join(OUT, "ck_UnetHR-efficientnet-b3-f0.pth.best")
    if os.path.exists(eff_f0):
        log_print(f"Found completed EfficientNet-B3 Fold 0 checkpoint ({eff_f0}) - Including in Test Inference!")
        test_ensemble_paths = ensemble_paths + [eff_f0]
    else:
        test_ensemble_paths = ensemble_paths

    log_print(f"Found {len(ensemble_paths)} balanced champion fold checkpoints:")
    for p in ensemble_paths:
        c = torch.load(p, map_location="cpu", weights_only=False)
        log_print(f"  - {os.path.basename(p)} | Single-Fold Score: {c['score']:.4f}")

    # ==================== STEP 1: LEAK-FREE 5-FOLD OUT-OF-FOLD EVALUATION ====================
    log_print("\n" + "=" * 80)
    log_print("STEP 1: COMPUTING LEAK-FREE 5-FOLD ENSEMBLE OUT-OF-FOLD (OOF) CROSS-VALIDATION")
    log_print("=" * 80)

    D_l, Ar_l, C_l, P_l, MX_l = [], [], [], [], []
    t_oof0 = time.time()

    for f in range(N_FOLDS):
        fold_models = [load_one(p) for p in ensemble_paths if f"-f{f}." in p]
        log_print(f"Evaluating Fold {f}/5 with {len(fold_models)} models (ResNet34-f{f} + ResNeXt50-f{f})...")
        vl = torch.utils.data.DataLoader(CachedDS(SPLITS[f][1], val_aug()), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)

        D, Ar, C, P, MX = [], [], [], [], []
        for x, y in vl:
            x, y = x.to(DEV), y.to(DEV)
            with torch.amp.autocast("cuda", enabled=DEV == "cuda"):
                segs, clss = [], []
                for m in fold_models:
                    s_, c_ = predict(m, x, tta=True)
                    segs.append(s_.float()); clss.append(c_.float())
                seg = torch.stack(segs).mean(0)
                cls = torch.stack(clss).mean(0)

            seg = seg.float(); ys = y.sum((2, 3)); hw = y.shape[2] * y.shape[3]; d, a = [], []
            for t_ in THRS:
                p = (seg > t_).float(); ps = p.sum((2, 3))
                d.append(2 * (p * y).sum((2, 3)) / (ps + ys + 1e-7)); a.append(ps / hw)
            D.append(torch.stack(d, -1).cpu()); Ar.append(torch.stack(a, -1).cpu()); C.append(cls.cpu())
            P.append((ys > 0).cpu()); MX.append(seg.amax((2, 3)).cpu())

        D_l.append(torch.cat(D).numpy()); Ar_l.append(torch.cat(Ar).numpy())
        C_l.append(torch.cat(C).numpy()); P_l.append(torch.cat(P).numpy()); MX_l.append(torch.cat(MX).numpy())
        del fold_models; torch.cuda.empty_cache()

    cat = lambda L: np.concatenate(L, 0)
    D, Ar, C, P, MX = cat(D_l), cat(Ar_l), cat(C_l), cat(P_l), cat(MX_l)

    s2, b2 = tune2(D, Ar, C, P, MX, decouple=True, use_mx=True)
    prms = [b[1] for b in b2]
    oof_score, res = score_with(prms, D, Ar, C, P, MX)

    log_print("\n" + "=" * 80)
    log_print(f"  >>> MASTER 10-MODEL 5-FOLD ENSEMBLE OOF PROXY SCORE: {oof_score:.4f} <<<")
    log_print("=" * 80)
    for c in range(4):
        te, td, mf, cg, tm = prms[c]
        log_print(f"  {DEFECTS[c]}: Score {res[c][0]:.4f} | Recall {res[c][3]:.3f} | Specificity {res[c][2]:.3f} | "
                  f"(te={THRS[te]}, td={THRS[td]}, min_frac={mf}, cls_thr={cg}, max_p={tm})")

    # Precision Capping for Test Prevalence Shift
    cal_prms = copy.deepcopy(prms)
    for c in range(4):
        if DEFECTS[c] == "defect_b":
            te, td, mf, cg, tm = cal_prms[c]
            cal_prms[c] = (te, td, max(mf, 3e-4), max(cg, 0.40), max(tm, 0.55))
        elif DEFECTS[c] == "defect_a":
            te, td, mf, cg, tm = cal_prms[c]
            cal_prms[c] = (te, td, max(mf, 1e-4), max(cg, 0.25), max(tm, 0.40))

    # ==================== STEP 2: TEST INFERENCE WITH 4-WAY FLIP TTA ====================
    log_print("\n" + "=" * 80)
    log_print(f"STEP 2: RUNNING 40-PASS TTA INFERENCE ON 3,000 TEST IMAGES ACROSS {len(test_ensemble_paths)} MODELS")
    log_print("=" * 80)

    ensure_test_cache()
    dl = torch.utils.data.DataLoader(TestDS(TEST_IDS), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)

    all_segs = np.zeros((len(TEST_IDS), 4, H0, W0), dtype=np.float32)
    all_clss = np.zeros((len(TEST_IDS), 4), dtype=np.float32)

    t_inf0 = time.time()
    for idx, p in enumerate(test_ensemble_paths):
        m = load_one(p)
        log_print(f"  [{idx+1}/{len(test_ensemble_paths)}] Predicting with {os.path.basename(p)} (4-way Flip TTA)...")
        ptr = 0
        with torch.no_grad():
            for x, hw in dl:
                x = x.to(DEV)
                with torch.amp.autocast("cuda", enabled=DEV == "cuda"):
                    seg, cls = predict(m, x, tta=True)
                B = seg.shape[0]
                all_segs[ptr:ptr+B] += seg.cpu().numpy()
                all_clss[ptr:ptr+B] += cls.cpu().numpy()
                ptr += B
        del m; torch.cuda.empty_cache()

    all_segs /= len(test_ensemble_paths)
    all_clss /= len(test_ensemble_paths)
    log_print(f"TTA probability maps aggregated in {time.time()-t_inf0:.1f}s.")

    # ==================== STEP 3: AREA-ADAPTIVE ENCODING & SUBMISSIONS ====================
    log_print("\nApplying Area-Adaptive Extent & Precision Capping to build submissions...")
    out_std, out_cal = {}, {}

    for k in range(len(TEST_IDS)):
        for c in range(4):
            pr = torch.from_numpy(all_segs[k, c])
            cls_val = float(all_clss[k, c])

            # Standard Area-Adaptive Prediction
            m_std = get_adaptive_mask(pr, prms[c], cls_val, use_adaptive=True)
            # Precision-Capped Area-Adaptive Prediction (75+ LB Target)
            m_cal = get_adaptive_mask(pr, cal_prms[c], cls_val, use_adaptive=True)

            out_std[(TEST_IDS[k], DEFECTS[c])] = rle_encode(m_std) if m_std is not None else " "
            out_cal[(TEST_IDS[k], DEFECTS[c])] = rle_encode(m_cal) if m_cal is not None else " "

    sub_std = pd.read_csv(SAMPLE_SUB)
    sub_std["mask_rle"] = [out_std[(i, d)] for i, d in zip(sub_std.image_id, sub_std.defect_type)]
    sub_std.to_csv("submission_local.csv", index=False)

    sub_cal = pd.read_csv(SAMPLE_SUB)
    sub_cal["mask_rle"] = [out_cal[(i, d)] for i, d in zip(sub_cal.image_id, sub_cal.defect_type)]
    sub_cal.to_csv("submission_local_calibrated.csv", index=False)

    # ==================== STEP 4: PREVALENCE AUDIT ====================
    ne_std = sub_std.assign(ne=sub_std.mask_rle.str.strip() != "").groupby("defect_type").ne.mean()
    ne_cal = sub_cal.assign(ne=sub_cal.mask_rle.str.strip() != "").groupby("defect_type").ne.mean()
    comp_df = pd.DataFrame({
        "Train Pos": df.groupby("defect_type").pos.mean(),
        "Est. True Test": pd.Series(TEST_EST_RATES),
        "Pred Std": ne_std,
        "Pred Calibrated (75+ LB)": ne_cal
    })

    log_print("\n" + "=" * 80)
    log_print("PREVALENCE AUDIT (Comparison against estimated true test defect rates):")
    log_print(comp_df.to_string())
    log_print("=" * 80)
    log_print("\nSUCCESS! Generated:")
    log_print(f"  1. submission_local.csv            ({os.path.getsize('submission_local.csv') / 1e6:.2f} MB)")
    log_print(f"  2. submission_local_calibrated.csv ({os.path.getsize('submission_local_calibrated.csv') / 1e6:.2f} MB)")
    log_print("=" * 80)

if __name__ == "__main__":
    main()
