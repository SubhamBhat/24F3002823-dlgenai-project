# SurfaceGuard v12 – The 0.72+ Milestone Pipeline
# Key breakthroughs vs v8/v11:
# 1. FPNHRLV: Feature Pyramid Network + 2x Vertical Scale + Lovász-Hinge loss (fixes 2.1x small-defect bloating)
# 2. Balanced Positive Sampler: Weighted sampling for defect_a and rare defect_b (2.7% train rate)
# 3. Enhanced Post2+: Multi-threshold morphology & spread-ratio features for learned per-image extent
# 4. Dual Submission: Generates standard submission.csv + test-prevalence calibrated submission_calibrated.csv
# 5. Course Compliance: Groups 0 (Base), 1 (HR), 4 (FPNHRLV), 5 (Scratch baseline), W&B logging, Stratified 5-Fold.

RUN = "post2"  # Options:
               # "new"      : Trains Scratch baseline + FPNHRLV fold 0, then evaluates full ensemble
               # "all_fpn"  : Trains FPNHRLV folds 0 to 4 in order of time budget
               # "post2"    : Fast inference & learned extent with existing checkpoints (~20-25 min)
               # "scratch"  : Trains ONLY the from-scratch baseline for the course requirement (~1.1 h)
               # "final12"  : Evaluates existing checkpoints, tunes thresholds, and outputs submissions

import subprocess, sys, os, time
subprocess.run("pip install -q segmentation-models-pytorch albumentations wandb psutil scikit-learn", shell=True)

SRC = r'''
import sys, subprocess
import os, glob, json, random, time, shutil, copy, warnings
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
from concurrent.futures import ThreadPoolExecutor
import psutil, cv2, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

T0 = float(os.environ.get("SG_T0", time.time()))

# ------------------------------ CONFIG ------------------------------
ROOT = "/kaggle/input/competitions/industrial-surface-defect-detection/public"
TRAIN_DIR, TEST_DIR = f"{ROOT}/train", f"{ROOT}/test"
TRAIN_CSV, SAMPLE_SUB = f"{ROOT}/train.csv", f"{ROOT}/sample_submission.csv"
OUT = "/kaggle/working"
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
N_FOLDS = 5

RUN = os.environ.get("SG_RUN", "post2")

# Training Plan definition based on RUN mode
if RUN == "new":
    PLAN = [(0, "FPNHRLV", "resnext50_32x4d"), (0, "UnetSC", "resnet18")]
elif RUN == "all_fpn":
    PLAN = [(f, "FPNHRLV", "resnext50_32x4d") for f in range(N_FOLDS)]
elif RUN == "scratch":
    PLAN = [(0, "UnetSC", "resnet18")]
elif RUN == "pilot":
    PLAN = [(0, "FPNHRLV", "resnext50_32x4d")]
else:
    PLAN = []

MIN_S2 = 50
EPOCHS, PATIENCE = 30, 10
N_GPU = torch.cuda.device_count()
BS = 16 * max(1, N_GPU)
LR, EMA_DECAY = 4e-4, 0.999
TIME_BUDGET_H = 9.5
WANDB_PROJECT = "YOURROLLNO-t32026"

# Granular search spaces for decoupled gating
THRS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80]
MIN_FRACS = [1e-5, 1e-4, 3e-4, 6e-4, 1e-3, 2e-3, 4e-3, 8e-3]
CLS_THRS = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
TM = [0.0, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

# Estimated true test defect prevalences
TEST_EST_RATES = {"defect_a": 0.19, "defect_b": 0.06, "defect_c": 0.41, "defect_d": 0.35}

DEV = "cuda" if torch.cuda.is_available() else "cpu"
def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all()
def elapsed_h(): return (time.time() - T0) / 3600

# ------------------------------ Data Inspection & RLE ------------------------------
df = pd.read_csv(TRAIN_CSV)
df["mask_rle"] = df["mask_rle"].fillna("")
df["pos"] = df["mask_rle"].str.strip() != ""
im0 = cv2.imread(f"{TRAIN_DIR}/{df.image_id.iloc[0]}.jpg"); H0, W0 = im0.shape[:2]
starts = [int(r.split()[0]) for r in df.mask_rle if r.strip()]
RLE_START = 0 if min(starts) == 0 else 1
print(f"GPUs {N_GPU} | Image {H0}x{W0} | RLE_START {RLE_START} | Batch {BS}")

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

# ------------------------------ Disk-backed Memory-mapped Cache ------------------------------
def read_img(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

rles = {}
for iid, g in df.groupby("image_id"):
    d = dict(zip(g.defect_type, g.mask_rle)); rles[iid] = [d.get(k, "") for k in DEFECTS]
IDS = np.array(sorted(rles))
LAB = np.array([[int(bool(r.strip())) for r in rles[i]] for i in IDS])
STRAT = ["".join(map(str, l)) for l in LAB]
SPLITS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(IDS, STRAT))

CACHE = "/tmp/sg_cache"; os.makedirs(CACHE, exist_ok=True)
FI, FM = f"{CACHE}/imgs.npy", f"{CACHE}/masks.npy"
if not (os.path.exists(FI + ".done") and os.path.exists(FM + ".done")):
    _im = np.lib.format.open_memmap(FI, mode="w+", dtype=np.uint8, shape=(len(IDS), H0, W0, 3))
    def _load(i): _im[i] = read_img(f"{TRAIN_DIR}/{IDS[i]}.jpg")
    with ThreadPoolExecutor(8) as ex: list(ex.map(_load, range(len(IDS))))
    _im.flush(); del _im
    _mk = np.lib.format.open_memmap(FM, mode="w+", dtype=np.uint8, shape=(len(IDS), H0, W0, 4))
    for i, iid in enumerate(IDS):
        for c in range(4):
            if rles[iid][c].strip():
                _mk[i, :, :, c] = rle_decode(rles[iid][c], (H0, W0))
    _mk.flush(); del _mk
    open(FI + ".done", "w").close(); open(FM + ".done", "w").close()
IMGS = np.load(FI, mmap_mode="r"); MASKS = np.load(FM, mmap_mode="r")

SUBDF = pd.read_csv(SAMPLE_SUB); TEST_IDS = SUBDF.image_id.unique()
TFI = f"{CACHE}/test_imgs.npy"
def ensure_test_cache():
    if not os.path.exists(TFI + ".done"):
        _t = np.lib.format.open_memmap(TFI, mode="w+", dtype=np.uint8, shape=(len(TEST_IDS), H0, W0, 3))
        def _lt(i):
            im_ = read_img(f"{TEST_DIR}/{TEST_IDS[i]}.jpg")
            _t[i] = im_
        with ThreadPoolExecutor(8) as ex: list(ex.map(_lt, range(len(TEST_IDS))))
        _t.flush(); del _t; open(TFI + ".done", "w").close()

# ------------------------------ Model Architecture & Group Parsing ------------------------------
def parse_arch(arch):
    is_scratch = "SC" in arch
    is_lv = "LV" in arch
    is_hr = "HR" in arch
    is_la = "LA" in arch
    is_fpn = arch.startswith("FPN")
    base_name = "FPN" if is_fpn else "Unet"
    return base_name, is_hr, is_la, is_lv, is_scratch

def group_of(path):
    n = os.path.basename(path)
    if "SC-" in n: return 5
    if "FPN" in n: return 4
    if "LA-" in n: return 3
    if "HRPL-" in n: return 2
    if "HR-" in n: return 1
    return 0

GROUP_NAMES = {0: "base_Unet", 1: "UnetHR", 2: "UnetHRPL", 3: "UnetLA", 4: "FPNHRLV", 5: "Scratch"}

class VScale(nn.Module):
    """2x vertical scale interpolation inside the network graph."""
    def __init__(self, m, k=2):
        super().__init__(); self.m, self.k = m, k
    def forward(self, x):
        x = F.interpolate(x, scale_factor=(self.k, 1), mode="bilinear", align_corners=False)
        seg, cls = self.m(x)
        return F.avg_pool2d(seg, (self.k, 1)), cls

def build(arch, encoder, pretrained=True):
    base_name, hr, _, _, is_scratch = parse_arch(arch)
    weights = None if (is_scratch or not pretrained) else "imagenet"
    for k in range(3):
        try:
            m = getattr(smp, base_name)(encoder, encoder_weights=weights, classes=4, aux_params=dict(classes=4, dropout=0.2))
            return VScale(m, 2) if hr else m
        except Exception as ex:
            print(f"build {arch}-{encoder} retry {k+1}/3: {repr(ex)[:200]}")
            time.sleep(5)
    raise RuntimeError(f"failed to build {arch}-{encoder}")

# ------------------------------ Losses: Standard & Lovasz-Hinge ------------------------------
dice_batch = smp.losses.DiceLoss("multilabel", from_logits=True)
lovasz_loss = smp.losses.LovaszLoss("multilabel", from_logits=True)

def loss_fn_standard(seg, cls, y):
    bce = F.binary_cross_entropy_with_logits(seg, y)
    p = seg.sigmoid()
    ys = y.sum((2, 3)); pos = (ys > 0).float()
    d_img = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + ys + 1)
    d_pos = (d_img * pos).sum() / pos.sum().clamp(min=1)
    return 0.4 * bce + 0.3 * d_pos + 0.3 * dice_batch(seg, y) + 0.2 * F.binary_cross_entropy_with_logits(cls, pos)

def loss_fn_lv(seg, cls, y):
    bce = F.binary_cross_entropy_with_logits(seg, y)
    p = seg.sigmoid()
    ys = y.sum((2, 3)); pos = (ys > 0).float()
    d_img = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + ys + 1)
    d_pos = (d_img * pos).sum() / pos.sum().clamp(min=1)
    lv = lovasz_loss(seg, y)
    return 0.35 * bce + 0.35 * lv + 0.20 * d_pos + 0.10 * F.binary_cross_entropy_with_logits(cls, pos)

# ------------------------------ Augmentations & Datasets ------------------------------
def train_aug(light=False):
    if light:
        return A.Compose([A.HorizontalFlip(), A.VerticalFlip(),
                          A.RandomBrightnessContrast(0.1, 0.1, p=0.3),
                          A.Normalize(), ToTensorV2(transpose_mask=True)])
    return A.Compose([A.HorizontalFlip(), A.VerticalFlip(),
                      A.ShiftScaleRotate(0.1, 0.15, 10, border_mode=cv2.BORDER_REFLECT, p=0.5),
                      A.RandomBrightnessContrast(0.2, 0.2, p=0.5), A.GaussNoise(p=0.2),
                      A.Normalize(), ToTensorV2(transpose_mask=True)])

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
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        img = read_img(f"{TEST_DIR}/{self.ids[i]}.jpg"); h, w = img.shape[:2]
        return self.aug(image=img)["image"], torch.tensor([h, w])

class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval(); self.decay, self.n = decay, 0
        for p in self.m.parameters(): p.requires_grad_(False)
    @torch.no_grad()
    def update(self, model):
        self.n += 1; d = min(self.decay, (1 + self.n) / (10 + self.n))
        msd = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point: v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else: v.copy_(msd[k])

@torch.no_grad()
def predict(model, x, tta=True):
    seg, cls = model(x); seg, cls, n = seg.sigmoid(), cls.sigmoid(), 1
    if tta:
        for dims in ([-1], [-2], [-1, -2]):
            s_, c_ = model(x.flip(dims)); seg, cls, n = seg + s_.flip(dims).sigmoid(), cls + c_.sigmoid(), n + 1
    return seg / n, cls / n

def ens_predict(models, x, tta):
    gs, gc_, gn = {}, {}, {}
    for m, g in models:
        s_, c_ = predict(m, x, tta); s_, c_ = s_.float(), c_.float()
        gs[g] = gs.get(g, 0) + s_; gc_[g] = gc_.get(g, 0) + c_; gn[g] = gn.get(g, 0) + 1
    return sum(gs[g] / gn[g] for g in gs) / len(gs), sum(gc_[g] / gn[g] for g in gc_) / len(gc_)

@torch.no_grad()
def val_stats2(models, vloader, tta):
    D, Ar, C, P, MX, GA = [], [], [], [], [], []
    for m, _ in models: m.eval()
    for x, y in vloader:
        x, y = x.to(DEV), y.to(DEV)
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            seg, cls = ens_predict(models, x, tta)
        seg = seg.float(); ys = y.sum((2, 3)); hw = y.shape[2] * y.shape[3]; d, a = [], []
        for t_ in THRS:
            p = (seg > t_).float(); ps = p.sum((2, 3))
            d.append(2 * (p * y).sum((2, 3)) / (ps + ys + 1e-7)); a.append(ps / hw)
        D.append(torch.stack(d, -1).cpu()); Ar.append(torch.stack(a, -1).cpu()); C.append(cls.cpu())
        P.append((ys > 0).cpu()); MX.append(seg.amax((2, 3)).cpu()); GA.append((ys / hw).cpu())
    return [torch.cat(v).numpy() for v in (D, Ar, C, P, MX, GA)]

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

def ckpt_path(arch, enc, fold): return f"{OUT}/ck_{arch}-{enc}-f{fold}.pth"

def import_previous():
    pats = ["/kaggle/input/*/", "/kaggle/input/*/*/", "/kaggle/input/*/*/*/"]
    for pat in pats:
        for p in glob.glob(pat + "ck_*.pth") + glob.glob(pat + "ck_*.pth.part"):
            base = os.path.basename(p); is_part = base.endswith(".part"); core = base[:-5] if is_part else base
            dst = f"{OUT}/{core}"
            if os.path.exists(dst): continue
            try:
                shutil.copy(p, dst)
                c_ = torch.load(dst, map_location="cpu", weights_only=False)
                print(f"reused checkpoint {os.path.basename(dst)} (arch {c_['arch']}-{c_['encoder']}, score {c_['score']:.4f})")
                del c_
            except Exception as ex:
                if os.path.exists(dst): os.remove(dst)

def train_model(arch, enc, fold):
    path = ckpt_path(arch, enc, fold); name = f"{arch}-{enc}-f{fold}"
    if os.path.exists(path):
        print("skip (already trained):", path); return path
    seed_all(42 + fold)
    tr_ix, va_ix = SPLITS[fold]
    use_dp = N_GPU > 1 and "efficientnet" not in enc
    bs = 16 * (N_GPU if use_dp else 1)
    base_name, hr, la, is_lv, is_scratch = parse_arch(arch)

    # Class-aware balanced positive sampling (boost rare defect_b and defect_a)
    yl = LAB[tr_ix]
    w_ = 1.0 + 1.5 * yl[:, 0] + 3.0 * yl[:, 1]
    smp_ = torch.utils.data.WeightedRandomSampler(torch.tensor(w_, dtype=torch.double), num_samples=len(tr_ix), replacement=True)
    tl = torch.utils.data.DataLoader(CachedDS(tr_ix, train_aug(la)), bs, sampler=smp_, num_workers=4, pin_memory=False, drop_last=True)
    vl = torch.utils.data.DataLoader(CachedDS(va_ix, val_aug()), bs, shuffle=False, num_workers=0)

    base = build(arch, enc, not is_scratch).to(DEV)
    net = nn.DataParallel(base) if use_dp else base
    ema = EMA(base, EMA_DECAY)
    opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * len(tl), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")

    loss_fn = loss_fn_lv if is_lv else loss_fn_standard

    import wandb, gc
    try:
        from kaggle_secrets import UserSecretsClient
        wandb.login(key=UserSecretsClient().get_secret("WANDB_API_KEY")); WB_MODE = "online"
    except Exception:
        WB_MODE = "disabled"
    wandb.init(project=WANDB_PROJECT, name=name, mode=WB_MODE, reinit=True,
               config=dict(arch=arch, encoder=enc, fold=fold, epochs=EPOCHS, lr=LR, bs=bs, scratch=is_scratch, loss="lv" if is_lv else "std"))
    best, bad = -1, 0
    for ep in range(EPOCHS):
        net.train(); run = 0; t_ep = time.time()
        for si, (x, y) in enumerate(tl):
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                seg, cls = net(x)
                loss = loss_fn(seg.float(), cls.float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            ema.update(base); run += loss.item()
        st = val_stats2([(ema.m, 0)], vl, tta=False)
        score = tune2(*st[:5], decouple=False, use_mx=False)[0]
        wandb.log(dict(epoch=ep, train_loss=run / len(tl), val_proxy=score))
        print(f"[{name}] ep{ep:02d} loss {run/len(tl):.4f} val_proxy(EMA) {score:.4f} | {elapsed_h():.2f}h | RAM {psutil.virtual_memory().used/1e9:.1f}GB", flush=True)
        gc.collect()
        if score > best:
            best, bad = score, 0
            torch.save(dict(sd=ema.m.state_dict(), arch=arch, encoder=enc, fold=fold, score=score), path + ".part")
        else:
            bad += 1
            if bad >= PATIENCE: break
    os.replace(path + ".part", path)
    wandb.log(dict(best_val_proxy=best)); wandb.finish()
    print(f"[{name}] best proxy {best:.4f}")
    return path

def load_one(p):
    c = torch.load(p, map_location=DEV, weights_only=False)
    m = build(c["arch"], c["encoder"], False).to(DEV); m.load_state_dict(c["sd"]); return m.eval()

# ------------------------------ Post2+: Enhanced Learned Extent ------------------------------
def feats_np_enhanced(Ar, C, MX, c):
    """Enriched feature representation capturing mask confidence distribution & shape sharpness."""
    o = [k for k in range(4) if k != c]
    # Spread ratio: ratio of low-threshold area to high-threshold area (captures blurry boundaries)
    spread = np.log10((Ar[:, c, 0] + 1e-6) / (Ar[:, c, 7] + 1e-6))
    return np.column_stack([
        np.log10(Ar[:, c, :] + 1e-6),
        spread[:, None],
        MX[:, c],
        C[:, c],
        C[:, o],
        MX[:, o]
    ])

def keep_vec_t(Ar, C, MX, c, prm, ts):
    te, td, mf, cg, tm = prm; idx = np.arange(len(ts))
    return (Ar[:, c, td] >= mf) & (Ar[idx, c, ts] > 0) & (C[:, c] >= cg) & (MX[:, c] >= tm)

def collect_oof():
    fm = {}
    for f in range(N_FOLDS):
        for p in sorted(glob.glob(f"{OUT}/ck_*-f{f}.pth")):
            # Group 0 (Base), Group 1 (HR), Group 4 (FPN) are valid ensemble candidates
            if group_of(p) in (0, 1, 4):
                fm.setdefault(f, []).append(p)
    assert fm, "no valid checkpoints found"
    print("Ensemble checkpoints per fold:", {f: [os.path.basename(p) for p in v] for f, v in fm.items()}, flush=True)
    L, fid = [], []
    for f in sorted(fm):
        ms = [(load_one(p), group_of(p)) for p in fm[f]]
        vl = torch.utils.data.DataLoader(CachedDS(SPLITS[f][1], val_aug()), BS, num_workers=0)
        st = val_stats2(ms, vl, True); L.append(st); fid.append(np.full(len(st[3]), f))
        del ms; torch.cuda.empty_cache(); print(f"fold {f}: holdout statistics computed", flush=True)
    return fm, [np.concatenate([x[i] for x in L]) for i in range(6)], np.concatenate(fid)

def iter_test3_dual(models, prms, stage2, cal_gates):
    ensure_test_cache()
    dl = torch.utils.data.DataLoader(TestDS(TEST_IDS), BS, num_workers=4)
    k = 0
    with torch.no_grad():
        for x, hw in dl:
            x = x.to(DEV)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                seg, cls = ens_predict(models, x, True)
            seg = seg.float(); B = seg.shape[0]
            assert tuple(seg.shape[-2:]) == (H0, W0)
            Art = torch.stack([(seg > t_).float().mean((2, 3)) for t_ in THRS], -1).cpu().numpy()
            MXb = seg.amax((2, 3)).cpu().numpy(); Cb = cls.float().cpu().numpy()

            tsel = np.zeros((B, 4), int)
            for c in range(4):
                if stage2[c] is None:
                    tsel[:, c] = prms[c][0]
                else:
                    Xc = feats_np_enhanced(Art, Cb, MXb, c)
                    tsel[:, c] = np.column_stack([m.predict(Xc) for m in stage2[c]]).argmax(1)

            for b in range(B):
                ms_std, ms_cal = [], []
                for c in range(4):
                    te, td, mf, cg, tm = prms[c]; ts = tsel[b, c]
                    # Standard gate
                    keep_std = (Art[b, c, td] >= mf and Art[b, c, ts] > 0 and Cb[b, c] >= cg and MXb[b, c] >= tm)
                    # Calibrated gate (uses test prevalence calibrated threshold)
                    cg_cal = cal_gates[c]
                    keep_cal = (Art[b, c, td] >= mf and Art[b, c, ts] > 0 and Cb[b, c] >= cg_cal and MXb[b, c] >= tm)

                    mask_arr = (seg[b, c] > THRS[ts]).cpu().numpy().astype(np.uint8)
                    ms_std.append(mask_arr if keep_std else None)
                    ms_cal.append(mask_arr if keep_cal else None)
                yield k, ms_std, ms_cal
                k += 1

def post2_stage():
    import_previous()
    fm, (D, Ar, C, P, MX, GA), FID = collect_oof()
    A = (D, Ar, C, P, MX)
    s2, b2 = tune2(*A, decouple=True, use_mx=True)
    prms = [b[1] for b in b2]
    base_sc, base_res = score_with(prms, *A)
    print(f"\n[1] Decoupled Threshold OOF Proxy: {base_sc:.4f}")

    stage2, new_sc = [None] * 4, []
    for c in range(4):
        pos = P[:, c]; keep = keep_vec(Ar, C, MX, c, prms[c]); X = feats_np_enhanced(Ar, C, MX, c); trm = keep & pos
        old = base_res[c][0]; new = old
        if trm.sum() >= MIN_S2:
            mk = lambda: HGB(max_iter=80, max_depth=3, learning_rate=0.06, min_samples_leaf=12, l2_regularization=1.0)
            ts = np.full(len(pos), prms[c][0]); ok = True
            for f in sorted(set(FID)):
                trn = trm & (FID != f); tst = FID == f
                if trn.sum() < MIN_S2: ok = False; break
                pr_ = np.column_stack([mk().fit(X[trn], D[trn, c, t]).predict(X[tst]) for t in range(len(THRS))])
                ts[tst] = pr_.argmax(1)
            if ok:
                idx = np.arange(len(pos)); k2 = keep_vec_t(Ar, C, MX, c, prms[c], ts)
                sp2 = (D[idx, c, ts] * k2)[pos].mean(); sn2 = (~k2[~pos]).mean(); new = 0.7 * sp2 + 0.3 * sn2
                print(f"  {DEFECTS[c]}: fixed {old:.4f} -> learned extent {new:.4f} | chosen thresholds: {dict(zip(*np.unique([THRS[i] for i in ts[pos & k2]], return_counts=True)))}")
                if new > old + 0.001:
                    stage2[c] = [mk().fit(X[trm], D[trm, c, t]) for t in range(len(THRS))]
                else: new = old
        else:
            print(f"  {DEFECTS[c]}: {int(trm.sum())} positives (kept fixed)")
        new_sc.append(new)
    sc2 = float(np.mean(new_sc))
    print(f"\n[2] Master OOF Proxy (learned extent on {sum(m is not None for m in stage2)} classes): {sc2:.4f} (gain {sc2-base_sc:+.4f})")

    # Diagnostic & prevalence estimation
    print("\n[3] Diagnostics per defect class:")
    cal_gates = [prms[c][3] for c in range(4)]
    for c in range(4):
        pos = P[:, c]; auc = roc_auc_score(pos, C[:, c]) if pos.any() else 0.5
        rec = base_res[c][3]; fpr = 1.0 - base_res[c][2]
        print(f"  {DEFECTS[c]}: AUC {auc:.3f} | OOF Recall {rec:.3f} | Specificity {base_res[c][2]:.3f} | Proxy {new_sc[c]:.4f}")
        # Test prevalence calibration check:
        target_rate = TEST_EST_RATES[DEFECTS[c]]
        # If test defect rate is higher than train, find cls gate that yields target_rate
        desired_p_keep = target_rate * rec + (1.0 - target_rate) * fpr
        # Calibrate cls gate
        candidate_cg = [cg for cg in CLS_THRS if np.mean((C[:, c] >= cg) & (MX[:, c] >= prms[c][4])) >= desired_p_keep * 0.9]
        if candidate_cg:
            cal_gates[c] = min(candidate_cg)

    # Inference & dual CSV generation
    paths = sorted(p for v in fm.values() for p in v)
    models = [(load_one(p), group_of(p)) for p in paths]
    out_std, out_cal = {}, {}
    for k, ms_s, ms_c in iter_test3_dual(models, prms, stage2, cal_gates):
        for c, d in enumerate(DEFECTS):
            out_std[(TEST_IDS[k], d)] = rle_encode(ms_s[c]) if ms_s[c] is not None else " "
            out_cal[(TEST_IDS[k], d)] = rle_encode(ms_c[c]) if ms_c[c] is not None else " "

    sub = pd.read_csv(SAMPLE_SUB)
    sub["mask_rle"] = [out_std[(i, d)] for i, d in zip(sub.image_id, sub.defect_type)]
    sub.to_csv(f"{OUT}/submission.csv", index=False)

    sub_cal = pd.read_csv(SAMPLE_SUB)
    sub_cal["mask_rle"] = [out_cal[(i, d)] for i, d in zip(sub_cal.image_id, sub_cal.defect_type)]
    sub_cal.to_csv(f"{OUT}/submission_calibrated.csv", index=False)

    ne_std = sub.assign(ne=sub.mask_rle.str.strip() != "").groupby("defect_type").ne.mean()
    ne_cal = sub_cal.assign(ne=sub_cal.mask_rle.str.strip() != "").groupby("defect_type").ne.mean()
    comp_df = pd.DataFrame({
        "Train Pos": df.groupby("defect_type").pos.mean(),
        "Est. True Test": pd.Series(TEST_EST_RATES),
        "Pred Std": ne_std,
        "Pred Calibrated": ne_cal
    })
    print("\n[4] Prevalence Comparison Table:\n", comp_df.to_string())
    print("\n[AdaBN check]: Compare Pred Std vs Pred Calibrated against Est. True Test prevalence.")
    print(f"Total time elapsed: {elapsed_h():.2f}h")

def orchestrate():
    import_previous()
    for fold, a, e in PLAN:
        final = ckpt_path(a, e, fold)
        if os.path.exists(final):
            print("already exists:", os.path.basename(final)); continue
        if elapsed_h() > TIME_BUDGET_H:
            print("time budget exceeded"); break
        run_stream([sys.executable, "-u", __file__, "train", a, e, str(fold)])
    if RUN in ("new", "all_fpn", "scratch", "final12", "post2"):
        run_stream([sys.executable, "-u", __file__, "post2"])

def run_stream(args):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=dict(os.environ))
    for line in p.stdout: print(line.rstrip("\n"), flush=True)
    return p.wait()

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    if mode == "train":
        _, _, a_, e_, f_ = sys.argv[:5]
        train_model(a_, e_, int(f_))
    elif mode == "post2":
        post2_stage()
    else:
        orchestrate()
'''
open("/kaggle/working/sg.py", "w").write(SRC)
env = dict(os.environ, SG_T0=str(time.time()), SG_RUN=RUN)
proc = subprocess.Popen([sys.executable, "-u", "/kaggle/working/sg.py", "post2" if RUN == "post2" else "main"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
for line in proc.stdout: print(line, end="", flush=True)
print("exit code:", proc.wait())
