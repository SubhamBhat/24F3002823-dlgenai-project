# ==============================================================================
# SurfaceGuard AI: SE-ResNeXt50 2-Fold Training + ConvNeXt Super-Ensemble
# Target: > 0.751 (Secure Top 5 on Leaderboard)
# Architecture: 2 Folds SE-ResNeXt50 (20 ep) + 5 Pretrained ConvNeXt Folds
# Total Runtime: ~3.5h on T4x2 / ~6h on Single T4 (Guaranteed < 12h limit)
# ==============================================================================
import subprocess, sys, os
print("Installing requirements...")
subprocess.run("pip install -q segmentation-models-pytorch albumentations timm wandb", shell=True)

import os, glob, time, random, copy, warnings
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from sklearn.model_selection import StratifiedKFold
import wandb

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ------------------------------------------------------------------------------
# WANDB SETUP (IIT Madras Student Account)
# ------------------------------------------------------------------------------
STUDENT_KEY = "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"
os.environ["WANDB_API_KEY"] = STUDENT_KEY
os.environ["WANDB_BASE_URL"] = "https://api.wandb.ai"

if os.path.exists("/root/.netrc"):
    try: os.remove("/root/.netrc")
    except Exception: pass

WANDB_ENTITY  = "24f3002823-indian-institute-of-technology-madras"
WANDB_PROJECT = "24f3002823-t32026"

try:
    wandb.login(key=STUDENT_KEY, relogin=True, force=True)
    print(f"✅ Logged in to W&B: {WANDB_ENTITY}")
except Exception as e:
    print("W&B Login Notice:", e)

# ------------------------------------------------------------------------------
# PIPELINE CONFIGURATION
# ------------------------------------------------------------------------------
DEV         = "cuda" if torch.cuda.is_available() else "cpu"
NEW_ENCODER = "tu-seresnext50_32x4d"  # SE Channel Attention + Grouped Convolutions
FOLDS_TO_TRAIN = [0, 1]              # 2 Folds of SE-ResNeXt
EPOCHS      = 20                     # 20 Epochs for complete convergence
PATIENCE    = 4                      # Early stopping patience
LR          = 5e-4                   # Optimal LR for SE-ResNeXt with OneCycle
EMA_DECAY   = 0.999
BS          = 16                     # 28M params fits BS=16 easily in 16GB VRAM!
ACCUM_STEPS = 1                      # Direct stepping for faster training
SCALE_K     = (2, 2)                 # 2x2 upscaling (256x1600 feature recovery)
DEFECTS     = ["defect_a", "defect_b", "defect_c", "defect_d"]

SESSION_START_TIME = time.time()
MAX_SESSION_HOURS  = 10.5            # Time watchdog to guarantee saving

print(f"Device: {DEV} | GPU: {torch.cuda.get_device_name(0)}")
print(f"Training: {NEW_ENCODER} | Folds={FOLDS_TO_TRAIN} | Epochs={EPOCHS} | BS={BS}")

# ------------------------------------------------------------------------------
# DATA PATHS
# ------------------------------------------------------------------------------
cands = glob.glob("/kaggle/input/**/industrial-surface-defect-detection/public", recursive=True)
if not cands:
    cands = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    ROOT = os.path.dirname(cands[0]) if cands else "/kaggle/input/industrial-surface-defect-detection/public"
else:
    ROOT = cands[0]

TRAIN_DIR = f"{ROOT}/train" if os.path.exists(f"{ROOT}/train") else glob.glob("/kaggle/input/**/train", recursive=True)[0]
TRAIN_CSV = f"{ROOT}/train.csv" if os.path.exists(f"{ROOT}/train.csv") else glob.glob("/kaggle/input/**/train.csv", recursive=True)[0]

test_cands = glob.glob("/kaggle/input/**/test", recursive=True)
TEST_DIR = test_cands[0] if test_cands else f"{ROOT}/test"

sub_cands = glob.glob("/kaggle/input/**/sample_submission.csv", recursive=True)
SAMPLE_SUB_CSV = sub_cands[0] if sub_cands else f"{ROOT}/sample_submission.csv"

OUT = "/kaggle/working"
CACHE = "/kaggle/working/cache"
os.makedirs(CACHE, exist_ok=True)

def seed_all(s=42):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# ------------------------------------------------------------------------------
# DATA LOADING & CACHING
# ------------------------------------------------------------------------------
df_tr = pd.read_csv(TRAIN_CSV); df_tr["mask_rle"] = df_tr["mask_rle"].fillna("")
im0 = cv2.imread(f"{TRAIN_DIR}/{df_tr.image_id.iloc[0]}.jpg"); H0, W0 = im0.shape[:2]
starts = [int(r.split()[0]) for r in df_tr.mask_rle if r.strip()]
RLE_START = 0 if min(starts) == 0 else 1

def rle_decode(rle, shape):
    h, w = shape; flat = np.zeros(h * w, np.uint8)
    if isinstance(rle, str) and rle.strip():
        a = np.array(rle.split(), dtype=np.int64)
        for st, ln in zip(a[0::2] - RLE_START, a[1::2]): flat[st:st + ln] = 1
    return flat.reshape(w, h).T

def rle_encode(mask):
    flat = mask.T.flatten()
    if not flat.any(): return ""
    dots = np.where(flat == 1)[0]
    runs = []
    prev = -2
    for b in dots:
        if b > prev + 1: runs.extend((b + RLE_START, 0))
        runs[-1] += 1
        prev = b
    return " ".join(map(str, runs))

rles = {}
for iid, g in df_tr.groupby("image_id"):
    d = dict(zip(g.defect_type, g.mask_rle)); rles[iid] = [d.get(k, "") for k in DEFECTS]
IDS = np.array(sorted(rles))
LAB = np.array([[int(bool(r.strip())) for r in rles[i]] for i in IDS])
SPLITS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(
    IDS, ["".join(map(str, l)) for l in LAB]))

FI, FM = f"{CACHE}/imgs.npy", f"{CACHE}/masks.npy"
if not (os.path.exists(FI + ".done") and os.path.exists(FM + ".done")):
    print("Building memory-mapped cache...")
    t0_c = time.time()
    _im = np.lib.format.open_memmap(FI, mode="w+", dtype=np.uint8, shape=(len(IDS), H0, W0, 3))
    def _load(i): _im[i] = cv2.cvtColor(cv2.imread(f"{TRAIN_DIR}/{IDS[i]}.jpg"), cv2.COLOR_BGR2RGB)
    with ThreadPoolExecutor(8) as ex: list(ex.map(_load, range(len(IDS))))
    _im.flush(); del _im
    _mk = np.lib.format.open_memmap(FM, mode="w+", dtype=np.uint8, shape=(len(IDS), H0, W0, 4))
    for i, iid in enumerate(IDS):
        for c in range(4): _mk[i, :, :, c] = rle_decode(rles[iid][c], (H0, W0))
    _mk.flush(); del _mk
    open(FI + ".done", "w").close(); open(FM + ".done", "w").close()
    print(f"Cache built in {time.time()-t0_c:.0f}s")

IMGS  = np.load(FI, mmap_mode="r")
MASKS = np.load(FM, mmap_mode="r")

# ------------------------------------------------------------------------------
# MODEL ARCHITECTURE
# ------------------------------------------------------------------------------
class ScaledUnet(nn.Module):
    def __init__(self, encoder_name, k):
        super().__init__()
        self.k = tuple(k)
        self.m = smp.Unet(encoder_name, encoder_weights="imagenet", classes=4, aux_params=dict(classes=4, dropout=0.2))

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.k, mode="bilinear", align_corners=False)
        seg, cls = self.m(x)
        return (F.avg_pool2d(seg, self.k) if self.k != (1, 1) else seg), cls

def build_model(encoder_name):
    return ScaledUnet(encoder_name, SCALE_K).to(DEV)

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

dice_batch = smp.losses.DiceLoss("multilabel", from_logits=True)
def loss_fn(seg, cls, y):
    bce = F.binary_cross_entropy_with_logits(seg, y)
    p = seg.sigmoid(); ys = y.sum((2, 3)); pos = (ys > 0).float()
    d_img = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + ys + 1)
    d_pos = (d_img * pos).sum() / pos.sum().clamp(min=1)
    return (0.40 * bce + 0.30 * d_pos + 0.20 * dice_batch(seg, y)
            + 0.10 * F.binary_cross_entropy_with_logits(cls, pos))

# ------------------------------------------------------------------------------
# STEP 1: DETECT ALL 5 EXISTING CONVNEXT CHECKPOINTS
# ------------------------------------------------------------------------------
print("\n" + "="*70)
print("SCANNING FOR EXISTING CONVNEXT CHAMPION CHECKPOINTS")
print("="*70)

search_dirs = [
    "/kaggle/input/**/paths*base*/*.pth",
    "/kaggle/input/**/paths*base1*/*.pth",
    "/kaggle/input/datasets/sb200512/paths*/*.pth",
    "/kaggle/working/ck_*.pth"
]

all_cands = []
for pattern in search_dirs:
    all_cands.extend(glob.glob(pattern, recursive=True))

unique_cps = {}
for cp in all_cands:
    bname = os.path.basename(cp)
    if bname.startswith("ck_") and bname.endswith(".pth") and "seresnext" not in bname:
        if bname not in unique_cps:
            unique_cps[bname] = cp

print(f"Found {len(unique_cps)} unique ConvNeXt champion checkpoint(s):")
ensemble_models = []

for bname, cp in unique_cps.items():
    if "convnextv2" in bname:
        enc = "tu-convnextv2_base.fcmae_ft_in22k_in1k"
    elif "convnext" in bname:
        enc = "tu-convnext_base.fb_in22k_ft_in1k"
    else:
        continue

    try:
        print(f"Loading {bname} ({enc})...")
        m = ScaledUnet(enc, SCALE_K).cpu()
        dat = torch.load(cp, map_location="cpu", weights_only=False)
        m.load_state_dict(dat.get("sd", dat))
        m.eval()
        ensemble_models.append((enc, m, bname))
        print(f"  ✅ Loaded: {bname}")
    except Exception as e:
        print(f"  ⚠️ Error loading {cp}: {e}")

print(f"Pre-loaded ConvNeXt Models: {len(ensemble_models)}")

# ------------------------------------------------------------------------------
# STEP 2: TRAIN 2 FOLDS OF SE-RESNEXT50 (CHANNEL ATTENTION ARCHITECTURE)
# ------------------------------------------------------------------------------
def train_aug():
    try:    noise = A.GaussNoise(var_limit=(10.0, 50.0), p=0.2)
    except: noise = A.GaussNoise(std_range=(0.02, 0.07), p=0.2)
    return A.Compose([
        A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.08, scale_limit=0.12, rotate_limit=10,
                           border_mode=cv2.BORDER_REFLECT, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        noise, A.Normalize(), ToTensorV2(transpose_mask=True)])

def val_aug(): return A.Compose([A.Normalize(), ToTensorV2(transpose_mask=True)])

class DS(torch.utils.data.Dataset):
    def __init__(self, ix, aug): self.ix, self.aug = ix, aug
    def __len__(self): return len(self.ix)
    def __getitem__(self, i):
        j = self.ix[i]
        o = self.aug(image=np.array(IMGS[j]), mask=np.array(MASKS[j]))
        return o["image"], o["mask"].float()

THRS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80]
FAST = dict(MF=[1e-4, 6e-4, 2e-3, 8e-3], CG=[0.0, .25, .45, .65, .85], TM=[0.0, .45, .65, .85])
FULL = dict(MF=[1e-5, 1e-4, 3e-4, 6e-4, 1e-3, 2e-3, 4e-3, 8e-3],
            CG=[0.0, .15, .25, .35, .45, .55, .65, .75, .85],
            TM=[0.0, .35, .45, .55, .65, .75, .85])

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

for fold in FOLDS_TO_TRAIN:
    elapsed_h = (time.time() - SESSION_START_TIME) / 3600.0
    if elapsed_h >= MAX_SESSION_HOURS:
        print(f"\n[Watchdog] Session time {elapsed_h:.2f}h >= {MAX_SESSION_HOURS}h. Moving to ensemble!")
        break

    seed_all(42 + fold); t0 = time.time()
    ck_path = f"{OUT}/ck_seresnext50_f{fold}.pth"
    print(f"\n{'='*70}\nTRAINING SE-RESNEXT50 | FOLD {fold} | EPOCHS {EPOCHS}\n{'='*70}", flush=True)

    wandb_run = wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name=f"seresnext50_f{fold}_ep{EPOCHS}",
        group="tri_architecture_ensemble",
        config={"encoder": NEW_ENCODER, "fold": fold, "epochs": EPOCHS, "lr": LR, "bs": BS},
        reinit=True
    )

    tr_ix, va_ix = SPLITS[fold]
    tl = torch.utils.data.DataLoader(
        DS(tr_ix, train_aug()), batch_size=BS, shuffle=True,
        num_workers=4, drop_last=True, persistent_workers=True)
    vl = torch.utils.data.DataLoader(
        DS(va_ix, val_aug()), batch_size=8, num_workers=2)

    model = build_model(NEW_ENCODER)
    ema   = EMA(model, EMA_DECAY)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=EPOCHS * len(tl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")
    best_sc, best_stats, best_weights = -1, None, None
    patience_cnt = 0

    for ep in range(EPOCHS):
        model.train(); rl = 0
        opt.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(tl):
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            with torch.amp.autocast("cuda"):
                seg, cls = model(x)
                loss = loss_fn(seg.float(), cls.float(), y)

            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step(); ema.update(model)
            rl += loss.item()

        torch.cuda.empty_cache()
        stats = val_stats(ema.m, vl)
        sc, _ = tune2(*stats, FAST)
        torch.cuda.empty_cache()

        epoch_loss = rl / len(tl)
        current_lr = opt.param_groups[0]['lr']
        print(f"[SE-ResNeXt f{fold}] ep{ep:02d}/{EPOCHS:02d} loss {epoch_loss:.4f} val_proxy {sc:.4f} | "
              f"{(time.time()-t0)/60:.1f}m", flush=True)

        wandb.log({"epoch": ep, "train_loss": epoch_loss, "val_proxy_fast": sc, "lr": current_lr})

        if sc > best_sc:
            best_sc, best_stats = sc, stats
            best_weights = copy.deepcopy(ema.m.state_dict())
            torch.save(dict(sd=best_weights, fold=fold, score=sc), ck_path)
            patience_cnt = 0
            print(f"  >>> Best checkpoint saved: {ck_path} (Score={sc:.4f})", flush=True)
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"  >>> Early stopping triggered after {PATIENCE} epochs without improvement.")
                break

    full_sc, res = tune2(*best_stats, FULL)
    print(f"\n[SE-ResNeXt f{fold}] Best Score: {full_sc:.4f} | " + " ".join(f"{DEFECTS[c][-1]}={res[c][0]:.4f}" for c in range(4)))
    wandb.log({"final_oof_score": full_sc})
    wandb_run.finish()

    new_eval_m = ScaledUnet(NEW_ENCODER, SCALE_K).cpu()
    new_eval_m.load_state_dict(best_weights)
    new_eval_m.eval()
    ensemble_models.append((NEW_ENCODER, new_eval_m, f"ck_seresnext50_f{fold}.pth"))

    del model, ema, opt; torch.cuda.empty_cache()

print(f"\n{'='*70}\nACTIVE ENSEMBLE MODELS READY FOR INFERENCE: {len(ensemble_models)}\n{'='*70}")
for enc, m, name in ensemble_models:
    print(f"  - {name} ({enc})")

# ------------------------------------------------------------------------------
# STEP 3: MATHEMATICAL OOF TUNE2 GRID SEARCH ACROSS FULL ENSEMBLE
# (Zero manual guessing: let the metric-aligned proxy optimize the exact thresholds!)
# ------------------------------------------------------------------------------
print("\n--- TUNING MULTI-ARCHITECTURE ENSEMBLE THRESHOLDS VIA TUNE2 ---")
for _, m, _ in ensemble_models:
    m.to(DEV)

oof_indices = np.concatenate([SPLITS[f][1] for f in [0, 1]])
vl = torch.utils.data.DataLoader(DS(oof_indices, val_aug()), batch_size=4, num_workers=2)

D_list, Ar_list, C_list, P_list, MX_list = [], [], [], [], []
with torch.no_grad():
    for x, y in vl:
        x, y = x.to(DEV), y.to(DEV)
        segs, clss = [], []
        for _, m, _ in ensemble_models:
            with torch.amp.autocast("cuda"): s, c = m(x)
            segs.append(s.float().sigmoid()); clss.append(c.float().sigmoid())

        seg = torch.stack(segs, 0).mean(0)
        cls = torch.stack(clss, 0).mean(0)

        ys = y.sum((2, 3)); hw = y.shape[2] * y.shape[3]; d, a = [], []
        for t_ in THRS:
            pp = (seg > t_).float(); ps = pp.sum((2, 3))
            d.append(2 * (pp * y).sum((2, 3)) / (ps + ys + 1e-7))
            a.append(ps / hw)
        D_list.append(torch.stack(d, -1).cpu())
        Ar_list.append(torch.stack(a, -1).cpu())
        C_list.append(cls.cpu()); P_list.append((ys > 0).cpu())
        MX_list.append(seg.amax((2, 3)).cpu())

ens_stats = [torch.cat(v).numpy() for v in (D_list, Ar_list, C_list, P_list, MX_list)]
ens_sc, ens_params = tune2(*ens_stats, FULL)
print(f"\n{'='*70}\n>>> TRI-ARCHITECTURE SUPER-ENSEMBLE OOF SCORE: {ens_sc:.4f} <<<\n{'='*70}")
for c in range(4):
    sc, (te, td, mf, cg, tm), sp, sn = ens_params[c]
    print(f"  {DEFECTS[c]}: score={sc:.4f} (Dice={sp:.4f}, Spec={sn:.4f}) | "
          f"bin_thr={THRS[te]}, min_area_thr={THRS[td]}, min_frac={mf}, cls_gate={cg}, max_p={tm}")

# ------------------------------------------------------------------------------
# STEP 4: 4-WAY TEST TIME AUGMENTATION (TTA) INFERENCE
# ------------------------------------------------------------------------------
print("\n--- GENERATING TEST PREDICTIONS WITH 4-WAY TTA ---")
df_sub_template = pd.read_csv(SAMPLE_SUB_CSV)
test_ids = sorted(df_sub_template["image_id"].unique())
print(f"Total test images: {len(test_ids)} ({len(df_sub_template)} rows)")

class TestDS(torch.utils.data.Dataset):
    def __init__(self, ids): self.ids = ids; self.aug = val_aug()
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        im = cv2.imread(f"{TEST_DIR}/{self.ids[i]}.jpg")
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        return self.aug(image=im)["image"], self.ids[i]

tl = torch.utils.data.DataLoader(TestDS(test_ids), batch_size=4, num_workers=2, shuffle=False)

records = []
with torch.no_grad():
    for x, batch_ids in tl:
        x = x.to(DEV)
        x_hf  = torch.flip(x, dims=[-1])
        x_vf  = torch.flip(x, dims=[-2])
        x_hvf = torch.flip(x, dims=[-1, -2])

        segs, clss = [], []
        for _, m, _ in ensemble_models:
            with torch.amp.autocast("cuda"):
                s1, c1 = m(x)
                s2, c2 = m(x_hf);  s2 = torch.flip(s2, dims=[-1])
                s3, c3 = m(x_vf);  s3 = torch.flip(s3, dims=[-2])
                s4, c4 = m(x_hvf); s4 = torch.flip(s4, dims=[-1, -2])

            s_avg = (s1.float().sigmoid() + s2.float().sigmoid() + s3.float().sigmoid() + s4.float().sigmoid()) / 4.0
            c_avg = (c1.float().sigmoid() + c2.float().sigmoid() + c3.float().sigmoid() + c4.float().sigmoid()) / 4.0
            segs.append(s_avg); clss.append(c_avg)

        seg_ens = torch.stack(segs, 0).mean(0).cpu().numpy()
        cls_ens = torch.stack(clss, 0).mean(0).cpu().numpy()

        B = seg_ens.shape[0]
        for b in range(B):
            iid = batch_ids[b]
            for c in range(4):
                _, (te, td, mf, cg, tm), _, _ = ens_params[c]
                t_bin, t_det = THRS[te], THRS[td]

                passes_cls  = (cls_ens[b, c] >= cg)
                passes_max  = (seg_ens[b, c].max() >= tm)
                mask_bin    = (seg_ens[b, c] > t_bin)
                area_det    = (seg_ens[b, c] > t_det).mean()
                passes_area = (area_det >= mf) and (mask_bin.sum() > 0)

                if passes_cls and passes_max and passes_area:
                    rle_str = rle_encode(mask_bin.astype(np.uint8))
                else:
                    rle_str = " "    # Space prevents Kaggle Null error!

                records.append({"image_id": iid, "defect_type": DEFECTS[c], "mask_rle": rle_str})

sub_df = pd.DataFrame(records)
final_sub = df_sub_template[["ID", "image_id", "defect_type"]].merge(
    sub_df, on=["image_id", "defect_type"], how="left"
)
final_sub["mask_rle"] = final_sub["mask_rle"].fillna(" ")

out_path = f"{OUT}/submission.csv"
final_sub.to_csv(out_path, index=False)

# Verification
check_df = pd.read_csv(out_path)
print(f"\n{'='*70}\nSUBMISSION VERIFICATION\n{'='*70}")
print(f"File: {out_path} ({os.path.getsize(out_path)/1024/1024:.2f} MB)")
print(f"Total Rows: {len(check_df)} | Nulls: {check_df.isna().sum().sum()}")
assert check_df.isna().sum().sum() == 0, "Error: Nulls found in submission!"
for d in DEFECTS:
    cnt = (final_sub[final_sub.defect_type == d]["mask_rle"].str.strip() != "").sum()
    print(f"  {d}: {cnt} positive images ({cnt/len(test_ids)*100:.1f}%)")
print("✅ Pipeline Complete! /kaggle/working/submission.csv is ready.")
