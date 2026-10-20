# SurfaceGuard – Full 5-Fold ConvNeXt-Base Training
# Backbone: tu-convnext_base.fb_in22k_ft_in1k (ImageNet-22K fine-tuned)
# Resolution: 2x2 isotropic upscaling (256x1600 input)
# Loss: 0.40*BCE + 0.30*PosDice + 0.20*BatchDice + 0.10*ClsBCE
# Memory config: BS=8, ACCUM_STEPS=2 (effective BS=16), val_BS=4

import os, glob, json, time, random, copy, warnings
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
ENCODER     = "tu-convnext_base.fb_in22k_ft_in1k"
EPOCHS      = 15      # 15 epochs per fold
LR          = 4e-4
EMA_DECAY   = 0.999
BS          = 8
ACCUM_STEPS = 2       # Effective BS = 16
SCALE_K     = (2, 2)

# Run remaining folds 3 and 4 to complete the 5-fold ensemble
FOLDS_TO_RUN  = [3, 4]
SKIP_EXISTING = True

cands = glob.glob("/kaggle/input/**/industrial-surface-defect-detection/public", recursive=True)
ROOT  = os.environ.get("SG_ROOT", "/kaggle/input/competitions/industrial-surface-defect-detection/public")
if not os.path.exists(ROOT) and cands: ROOT = cands[0]
TRAIN_DIR, TRAIN_CSV = f"{ROOT}/train", f"{ROOT}/train.csv"
OUT   = os.environ.get("SG_OUT", "/home/riftuser/out")
CACHE = os.environ.get("SG_CACHE", "/home/riftuser/cache")
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)

DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
DEV = "cuda"
THRS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80]
FAST = dict(MF=[1e-4,6e-4,2e-3,8e-3], CG=[0.0,.25,.45,.65,.85], TM=[0.0,.45,.65,.85])
FULL = dict(MF=[1e-5,1e-4,3e-4,6e-4,1e-3,2e-3,4e-3,8e-3],
            CG=[0.0,.15,.25,.35,.45,.55,.65,.75,.85],
            TM=[0.0,.35,.45,.55,.65,.75,.85])

def seed_all(s=42):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# ──────────────────────────────────────────────────────────────────────────────
# DATA & CACHE
# ──────────────────────────────────────────────────────────────────────────────
df = pd.read_csv(TRAIN_CSV); df["mask_rle"] = df["mask_rle"].fillna("")
im0 = cv2.imread(f"{TRAIN_DIR}/{df.image_id.iloc[0]}.jpg"); H0, W0 = im0.shape[:2]
starts = [int(r.split()[0]) for r in df.mask_rle if r.strip()]
RLE_START = 0 if min(starts) == 0 else 1

def rle_decode(rle, shape):
    h, w = shape; flat = np.zeros(h * w, np.uint8)
    if isinstance(rle, str) and rle.strip():
        a = np.array(rle.split(), dtype=np.int64)
        for st, ln in zip(a[0::2] - RLE_START, a[1::2]): flat[st:st + ln] = 1
    return flat.reshape(w, h).T

rles = {}
for iid, g in df.groupby("image_id"):
    d = dict(zip(g.defect_type, g.mask_rle)); rles[iid] = [d.get(k, "") for k in DEFECTS]
IDS  = np.array(sorted(rles))
LAB  = np.array([[int(bool(r.strip())) for r in rles[i]] for i in IDS])
SPLITS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(
    IDS, ["".join(map(str, l)) for l in LAB]))
print(f"Dataset: N={len(IDS)} | {H0}x{W0} | Stratified 5-Fold ready.")

FI, FM = f"{CACHE}/imgs.npy", f"{CACHE}/masks.npy"
if not (os.path.exists(FI + ".done") and os.path.exists(FM + ".done")):
    print("Building image cache...")
    t = time.time()
    _im = np.lib.format.open_memmap(FI, mode="w+", dtype=np.uint8, shape=(len(IDS), H0, W0, 3))
    def _load(i): _im[i] = cv2.cvtColor(cv2.imread(f"{TRAIN_DIR}/{IDS[i]}.jpg"), cv2.COLOR_BGR2RGB)
    with ThreadPoolExecutor(8) as ex: list(ex.map(_load, range(len(IDS))))
    _im.flush(); del _im
    _mk = np.lib.format.open_memmap(FM, mode="w+", dtype=np.uint8, shape=(len(IDS), H0, W0, 4))
    for i, iid in enumerate(IDS):
        for c in range(4): _mk[i, :, :, c] = rle_decode(rles[iid][c], (H0, W0))
    _mk.flush(); del _mk
    open(FI + ".done", "w").close(); open(FM + ".done", "w").close()
    print(f"Cache built in {time.time()-t:.0f}s")

IMGS  = np.load(FI, mmap_mode="r")
MASKS = np.load(FM, mmap_mode="r")

# ──────────────────────────────────────────────────────────────────────────────
# AUGMENTATIONS
# ──────────────────────────────────────────────────────────────────────────────
def train_aug():
    try:    noise = A.GaussNoise(var_limit=(10.0, 50.0), p=0.2)
    except: noise = A.GaussNoise(std_range=(0.02, 0.07), p=0.2)
    return A.Compose([
        A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.08, scale_limit=0.12, rotate_limit=10,
                           border_mode=cv2.BORDER_REFLECT, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        noise, A.Normalize(), ToTensorV2(transpose_mask=True)])

def val_aug():
    return A.Compose([A.Normalize(), ToTensorV2(transpose_mask=True)])

class DS(torch.utils.data.Dataset):
    def __init__(self, ix, aug): self.ix, self.aug = ix, aug
    def __len__(self): return len(self.ix)
    def __getitem__(self, i):
        j = self.ix[i]
        o = self.aug(image=np.array(IMGS[j]), mask=np.array(MASKS[j]))
        return o["image"], o["mask"].float()

# ──────────────────────────────────────────────────────────────────────────────
# MODEL ARCHITECTURE
# ──────────────────────────────────────────────────────────────────────────────
class Scaled(nn.Module):
    def __init__(self, m, k): super().__init__(); self.m, self.k = m, tuple(k)
    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.k, mode="bilinear", align_corners=False)
        seg, cls = self.m(x)
        return (F.avg_pool2d(seg, self.k) if self.k != (1, 1) else seg), cls

def build_model():
    m = smp.Unet(
        ENCODER,
        encoder_weights="imagenet",
        classes=4,
        aux_params=dict(classes=4, dropout=0.2)
    )
    return Scaled(m, SCALE_K)

# ──────────────────────────────────────────────────────────────────────────────
# LOSS & EMA
# ──────────────────────────────────────────────────────────────────────────────
dice_batch = smp.losses.DiceLoss("multilabel", from_logits=True)

def loss_fn(seg, cls, y):
    bce = F.binary_cross_entropy_with_logits(seg, y)
    p   = seg.sigmoid(); ys = y.sum((2, 3))
    pos = (ys > 0).float()
    d_img = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + ys + 1)
    d_pos = (d_img * pos).sum() / pos.sum().clamp(min=1)
    return (0.40 * bce + 0.30 * d_pos + 0.20 * dice_batch(seg, y)
            + 0.10 * F.binary_cross_entropy_with_logits(cls, pos))

class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        self.decay, self.n = decay, 0
        for p in self.m.parameters(): p.requires_grad_(False)
    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        msd = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point: v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else: v.copy_(msd[k])

# ──────────────────────────────────────────────────────────────────────────────
# EVALUATION METRICS
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def val_stats(model, vl):
    model.eval(); D, Ar, C, P, MX = [], [], [], [], []
    for x, y in vl:
        x, y = x.to(DEV), y.to(DEV)
        with torch.amp.autocast("cuda"): seg, cls = model(x)
        seg, cls = seg.float().sigmoid(), cls.float().sigmoid()
        ys = y.sum((2, 3)); hw = y.shape[2] * y.shape[3]; d, a = [], []
        for t_ in THRS:
            pp = (seg > t_).float(); ps = pp.sum((2, 3))
            d.append(2 * (pp * y).sum((2, 3)) / (ps + ys + 1e-7))
            a.append(ps / hw)
        D.append(torch.stack(d, -1).cpu()); Ar.append(torch.stack(a, -1).cpu())
        C.append(cls.cpu()); P.append((ys > 0).cpu()); MX.append(seg.amax((2, 3)).cpu())
    return [torch.cat(v).numpy() for v in (D, Ar, C, P, MX)]

def tune2(D, Ar, C, P, MX, G):
    out, tot = [], 0
    for c in range(4):
        pos = P[:, c]; b = (-1, None, 0, 0)
        for te in range(len(THRS)):
            dpos = D[pos, c, te]
            for td in range(len(THRS)):
                for mf in G["MF"]:
                    k0 = (Ar[:, c, td] >= mf) & (Ar[:, c, te] > 0)
                    for cg in G["CG"]:
                        k1 = k0 & (C[:, c] >= cg)
                        for tm in G["TM"]:
                            keep = k1 & (MX[:, c] >= tm)
                            sp = (dpos * keep[pos]).mean() if pos.any() else 0.0
                            sn = (~keep[~pos]).mean() if (~pos).any() else 1.0
                            sc = 0.7 * sp + 0.3 * sn
                            if sc > b[0]: b = (sc, (te, td, mf, cg, tm), sp, sn)
        out.append(b); tot += b[0] / 4
    return tot, out

# ──────────────────────────────────────────────────────────────────────────────
# TRAIN SINGLE FOLD
# ──────────────────────────────────────────────────────────────────────────────
def train_fold(fold):
    ck_path = f"{OUT}/ck_convnext_base_f{fold}.pth"
    if fold == 0 and os.path.exists(f"{OUT}/ck_CN_base_f0.pth") and not os.path.exists(ck_path):
        import shutil
        shutil.copyfile(f"{OUT}/ck_CN_base_f0.pth", ck_path)
        print(f"[Fold {fold}] Found existing checkpoint from experiment! Copied to {ck_path}")

    if SKIP_EXISTING and os.path.exists(ck_path):
        print(f"[Fold {fold}] Checkpoint {ck_path} already exists. Skipping training!")
        dat = torch.load(ck_path, map_location="cpu", weights_only=False)
        print(f"[Fold {fold}] Loaded existing score: {dat.get('score', 'N/A')}")
        return dat.get('score', 0.6957)

    seed_all(42 + fold); t0 = time.time()
    print(f"\n{'='*60}\n>>> STARTING TRAINING: FOLD {fold} / 4\n{'='*60}", flush=True)

    tr_ix, va_ix = SPLITS[fold]
    tl = torch.utils.data.DataLoader(
        DS(tr_ix, train_aug()), batch_size=BS,
        shuffle=True, num_workers=4, drop_last=True, persistent_workers=True)
    vl = torch.utils.data.DataLoader(
        DS(va_ix, val_aug()), batch_size=4, num_workers=2)

    model = build_model().to(DEV)
    ema   = EMA(model, EMA_DECAY)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    updates_per_epoch = len(tl) // ACCUM_STEPS
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=EPOCHS * updates_per_epoch, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")
    best, best_stats = -1, None

    for ep in range(EPOCHS):
        model.train(); rl = 0
        opt.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(tl):
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            with torch.amp.autocast("cuda"):
                seg, cls = model(x)
                loss = loss_fn(seg.float(), cls.float(), y)
                loss = loss / ACCUM_STEPS

            scaler.scale(loss).backward()

            if (step + 1) % ACCUM_STEPS == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                ema.update(model)

            rl += loss.item() * ACCUM_STEPS

        torch.cuda.empty_cache()
        stats = val_stats(ema.m, vl)
        sc, _ = tune2(*stats, FAST)
        torch.cuda.empty_cache()

        print(f"[Fold {fold}] ep{ep:02d}/{EPOCHS:02d} loss {rl/len(tl):.4f} val_proxy {sc:.4f} | "
              f"{(time.time()-t0)/60:.1f}m elapsed", flush=True)

        if sc > best:
            best, best_stats = sc, stats
            torch.save(dict(
                sd=ema.m.state_dict(),
                fold=fold,
                encoder=ENCODER,
                score=sc,
                scale_k=SCALE_K
            ), ck_path)
            print(f"  >>> Best model saved: {ck_path} (score={sc:.4f})", flush=True)

    full, res = tune2(*best_stats, FULL)
    print(f"\n[Fold {fold}] COMPLETE! Final Full Grid Proxy: {full:.4f}")
    print("Per-defect: " + " ".join(f"{DEFECTS[c][-1]}={res[c][0]:.4f}" for c in range(4)), flush=True)

    del model, ema, opt; torch.cuda.empty_cache()
    return full

# ──────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    scores = {}
    total_start = time.time()
    for f in FOLDS_TO_RUN:
        scores[f] = train_fold(f)

    print("\n" + "="*70)
    print("5-FOLD CONVNEXT-BASE TRAINING SUMMARY")
    print("="*70)
    for f, sc in scores.items():
        print(f"Fold {f}: score = {sc:.4f}")
    mean_sc = np.mean(list(scores.values()))
    print(f"\nMean OOF Proxy Score: {mean_sc:.4f}")
    print(f"Total time: {(time.time()-total_start)/3600:.2f} hours")
    print("="*70)
