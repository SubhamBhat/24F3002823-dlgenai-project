# SurfaceGuard – ConvNeXt IN-22K Experiment (V100, fold-0, 12 epochs)
# Combines the two known wins:
#   - 2x2 isotropic upscaling (E1: +0.017 over E0 at 12 ep)
#   - ConvNeXt backbone pretrained on ImageNet-22K (21841 classes vs IN-1K's 1000)
#
# Variants run (in order):
#   CN_base  : Unet + 2x2 + convnext_base (IN-22K -> IN-1K fine-tune)
#   CN_v2    : Unet + 2x2 + convnextv2_base (FCMAE + IN-22K fine-tune)
#
# Reference baselines (from prior experiments, same fold-0, 12 epochs):
#   E0_base  = 0.6158  (Unet, resnet34, 1x vertical only)
#   E1_2x2   = 0.6327  (Unet, resnet34, 2x2)
#
# Decision rule: if any CN variant > 0.6358 (+0.02 over E0), retrain all 5 folds.
#
# V100 setup:
#   source ~/venv/bin/activate
#   pip install timm --upgrade   # needs timm >= 0.6 for tu- encoders
#   export SG_ROOT=$HOME/data/public SG_OUT=$HOME/out SG_CACHE=$HOME/cache
#   python convnext_experiment.py 2>&1 | tee convnext.log

import subprocess, sys
# Install smp + timm if not present (V100 venv may already have them)
subprocess.run("pip install -q segmentation-models-pytorch albumentations scikit-learn timm", shell=True)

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
FOLD   = 0
EPOCHS = 12
LR     = 4e-4     # slightly lower than resnet (6e-4); ConvNeXt needs gentler warmup
EMA_DECAY = 0.999
ACCUM_STEPS = 2   # 8 * 2 = effective batch size 16

# Edit RUN to run only one variant, e.g. RUN="CN_base"
RUN = "CN_base,CN_v2"

VARIANTS = {
    # 2x2 upscaling + ConvNeXt-Base pretrained IN-22K -> IN-1K
    "CN_base": dict(
        encoder="tu-convnext_base.fb_in22k_ft_in1k",
        k=(2, 2), net="Unet", loss="base", bs=8,
    ),
    # 2x2 upscaling + ConvNeXtV2-Base (FCMAE + IN-22K)
    "CN_v2": dict(
        encoder="tu-convnextv2_base.fcmae_ft_in22k_in1k",
        k=(2, 2), net="Unet", loss="base", bs=8,
    ),
}

# ──────────────────────────────────────────────────────────────────────────────
# PATHS  (works on V100 VM and Kaggle)
# ──────────────────────────────────────────────────────────────────────────────
cands = glob.glob("/kaggle/input/**/industrial-surface-defect-detection/public", recursive=True)
ROOT  = os.environ.get("SG_ROOT", "/kaggle/input/competitions/industrial-surface-defect-detection/public")
if not os.path.exists(ROOT) and cands: ROOT = cands[0]
TRAIN_DIR, TRAIN_CSV = f"{ROOT}/train", f"{ROOT}/train.csv"
OUT   = os.environ.get("SG_OUT",   "/kaggle/working")
CACHE = os.environ.get("SG_CACHE", "/tmp/sg_cache")
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)

DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
DEV = "cuda"
THRS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80]
FULL = dict(MF=[1e-5,1e-4,3e-4,6e-4,1e-3,2e-3,4e-3,8e-3],
            CG=[0.0,.15,.25,.35,.45,.55,.65,.75,.85],
            TM=[0.0,.35,.45,.55,.65,.75,.85])
FAST = dict(MF=[1e-4,6e-4,2e-3,8e-3],
            CG=[0.0,.25,.45,.65,.85],
            TM=[0.0,.45,.65,.85])

def seed_all(s=42):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# ──────────────────────────────────────────────────────────────────────────────
# DATA / CACHE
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
print(f"Image {H0}x{W0} | RLE_START {RLE_START} | N={len(IDS)} | fold{FOLD} val={len(SPLITS[FOLD][1])}")

FI, FM = f"{CACHE}/imgs.npy", f"{CACHE}/masks.npy"
if not (os.path.exists(FI + ".done") and os.path.exists(FM + ".done")):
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
    print(f"cache built in {time.time()-t:.0f}s")
else:
    print("Cache already exists — skipping rebuild.")
IMGS  = np.load(FI, mmap_mode="r")
MASKS = np.load(FM, mmap_mode="r")

# ──────────────────────────────────────────────────────────────────────────────
# AUGMENTATION / DATASET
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
# MODEL  (Scaled wrapper: upsample input, downsample output)
# ──────────────────────────────────────────────────────────────────────────────
class Scaled(nn.Module):
    def __init__(self, m, k): super().__init__(); self.m, self.k = m, tuple(k)
    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.k, mode="bilinear", align_corners=False)
        seg, cls = self.m(x)
        return (F.avg_pool2d(seg, self.k) if self.k != (1, 1) else seg), cls

def build(cfg):
    enc = cfg["encoder"]
    print(f"  Building {cfg['net']} with encoder={enc}", flush=True)
    m = getattr(smp, cfg["net"])(
        enc,
        encoder_weights="imagenet",   # downloads IN-1K or IN-22K fine-tuned weights via timm
        classes=4,
        aux_params=dict(classes=4, dropout=0.2)
    )
    return Scaled(m, cfg["k"])

# ──────────────────────────────────────────────────────────────────────────────
# LOSS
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

# ──────────────────────────────────────────────────────────────────────────────
# EMA
# ──────────────────────────────────────────────────────────────────────────────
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
# EVAL / TUNING  (same proxy as before: 0.7*FgDice + 0.3*Spec)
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
# TRAIN ONE VARIANT
# ──────────────────────────────────────────────────────────────────────────────
def run(name):
    cfg = VARIANTS[name]; seed_all(); t0 = time.time()
    print(f"\n{'='*60}\nStarting {name}\n{'='*60}", flush=True)
    tr_ix, va_ix = SPLITS[FOLD]
    tl = torch.utils.data.DataLoader(
        DS(tr_ix, train_aug()), batch_size=cfg["bs"],
        shuffle=True, num_workers=4, drop_last=True, persistent_workers=True)
    vl = torch.utils.data.DataLoader(
        DS(va_ix, val_aug()), batch_size=4, num_workers=2)   # safe val BS for V100

    model = build(cfg).to(DEV)
    ema   = EMA(model, EMA_DECAY)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    NEP   = cfg.get("ep", EPOCHS)
    updates_per_epoch = len(tl) // ACCUM_STEPS
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=NEP * updates_per_epoch, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")
    best, best_stats = -1, None

    for ep in range(NEP):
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
        stats = val_stats(ema.m, vl); sc, _ = tune2(*stats, FAST)
        torch.cuda.empty_cache()
        print(f"[{name}] ep{ep:02d} loss {rl/len(tl):.4f} val_proxy(fast) {sc:.4f} | "
              f"{(time.time()-t0)/60:.1f} min", flush=True)
        if sc > best:
            best, best_stats = sc, stats
            torch.save(dict(sd=ema.m.state_dict(), cfg=cfg,
                            encoder=cfg["encoder"], score=sc),
                       f"{OUT}/ck_{name}_f{FOLD}.pth")

    full, res = tune2(*best_stats, FULL)
    print(f"[{name}] FINAL full-grid proxy {full:.4f} | per-defect "
          + " ".join(f"{DEFECTS[c][-1]}={res[c][0]:.4f}" for c in range(4)), flush=True)
    del model, ema, opt; torch.cuda.empty_cache()
    return dict(name=name, full=full, per=[r[0] for r in res],
                minutes=(time.time() - t0) / 60)

# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
results = []
for n in [s.strip() for s in RUN.split(",") if s.strip()]:
    results.append(run(n))
    json.dump(results, open(f"{OUT}/convnext_results.json", "w"), indent=1)

print("\n" + "=" * 70)
print("RESULTS (fold-0 proxy; baselines: E0=0.6158, E1_2x2=0.6327, resnet34)")
print("=" * 70)
for r in results:
    delta = r["full"] - 0.6158
    print(f"{r['name']:<10} full={r['full']:.4f}  Δ={delta:+.4f}  "
          f"a={r['per'][0]:.3f} b={r['per'][1]:.3f} c={r['per'][2]:.3f} d={r['per'][3]:.3f}  "
          f"({r['minutes']:.0f} min)")
print("\nDecision rule: if any variant >= 0.6358 (+0.02 over E0=0.6158), retrain all 5 folds.")
