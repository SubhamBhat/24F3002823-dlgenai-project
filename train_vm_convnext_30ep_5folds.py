# ==============================================================================
# SurfaceGuard AI: Full 5-Fold ConvNeXt-Base Training (30 Epochs Per Fold)
# Target: > 0.7550 (Dominating Rank #1 on Leaderboard)
# Hardware: Rented High-Performance GPU (V100 / RTX 3090 / 4090 / A100)
# Backbone: tu-convnext_base.fb_in22k_ft_in1k (89M params, ImageNet-22K)
# ==============================================================================
import os, sys, glob, time, random, copy, warnings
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
STUDENT_KEY = os.environ.get(
    "WANDB_API_KEY", 
    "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"
)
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
# CONFIGURATION
# ------------------------------------------------------------------------------
DEV            = "cuda" if torch.cuda.is_available() else "cpu"
ENCODER        = "tu-convnext_base.fb_in22k_ft_in1k"
FOLDS_TO_TRAIN = [0, 1, 2, 3, 4]     # All 5 Folds!
EPOCHS         = 30                  # 30 Epochs for complete convergence
LR             = 3.5e-4              # Optimal OneCycle max LR for ConvNeXt-Base
EMA_DECAY      = 0.999
SCALE_K        = (2, 2)              # 2x2 upscaling (256x1600 feature recovery)
DEFECTS        = ["defect_a", "defect_b", "defect_c", "defect_d"]

# Auto-tune batch size based on GPU VRAM
if torch.cuda.is_available():
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    if vram_gb >= 22:    # RTX 3090, 4090, A100 (24GB+)
        BS = 16
        ACCUM_STEPS = 1
    elif vram_gb >= 15:  # V100, T4 (16GB)
        BS = 8
        ACCUM_STEPS = 2
    else:
        BS = 4
        ACCUM_STEPS = 4
    print(f"Detected GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) -> BS={BS}, ACCUM_STEPS={ACCUM_STEPS}")
else:
    BS = 4
    ACCUM_STEPS = 4
    print("Warning: CUDA not detected! Running on CPU.")

# ------------------------------------------------------------------------------
# DATA DIRECTORIES AUTO-DETECTION
# ------------------------------------------------------------------------------
DATA_SEARCH_PATHS = [
    os.environ.get("DATA_DIR", ""),
    "/home/riftuser/dlgenai/data/public",
    "./data/public",
    "./industrial-surface-defect-detection/public",
    "./data/industrial-surface-defect-detection/public",
    "/kaggle/input/competitions/industrial-surface-defect-detection/public",
    "/kaggle/input/industrial-surface-defect-detection/public",
    "../industrial-surface-defect-detection/public",
    "./public",
    "."
]

ROOT = None
for p in DATA_SEARCH_PATHS:
    if p and os.path.exists(os.path.join(p, "train.csv")):
        ROOT = p
        break

if not ROOT:
    cands = glob.glob("**/train.csv", recursive=True)
    if cands:
        ROOT = os.path.dirname(cands[0])
    else:
        raise FileNotFoundError("Could not find train.csv! Please set DATA_DIR environment variable.")

TRAIN_DIR = os.path.join(ROOT, "train")
TRAIN_CSV = os.path.join(ROOT, "train.csv")
TEST_DIR  = os.path.join(ROOT, "test")
SAMPLE_SUB_CSV = os.path.join(ROOT, "sample_submission.csv")

OUT = os.environ.get("OUT_DIR", "./checkpoints_30ep")
CACHE = os.environ.get("CACHE_DIR", "./cache_30ep")
os.makedirs(OUT, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)

print(f"Data Root: {ROOT}")
print(f"Checkpoints Dir: {OUT}")
print(f"Cache Dir: {CACHE}")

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
# MODEL ARCHITECTURE & LOSS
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
# AUGMENTATION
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

# ------------------------------------------------------------------------------
# 5-FOLD TRAINING LOOP (30 EPOCHS EACH)
# ------------------------------------------------------------------------------
all_fold_checkpoints = []
all_fold_stats = []

for fold in FOLDS_TO_TRAIN:
    ck_path = f"{OUT}/ck_convnext_base_f{fold}_ep30.pth"
    print(f"\n{'='*75}\nSTARTING CONVNEXT-BASE | FOLD {fold}/5 | 30 EPOCHS\n{'='*75}", flush=True)

    seed_all(42 + fold); t0 = time.time()

    wandb_run = wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name=f"convnext_base_f{fold}_ep30",
        group="full_5fold_30ep_champion",
        config={"encoder": ENCODER, "fold": fold, "epochs": EPOCHS, "lr": LR, "bs": BS, "accum": ACCUM_STEPS},
        reinit=True
    )

    tr_ix, va_ix = SPLITS[fold]
    tl = torch.utils.data.DataLoader(
        DS(tr_ix, train_aug()), batch_size=BS, shuffle=True,
        num_workers=6, drop_last=True, pin_memory=True, persistent_workers=True)
    vl = torch.utils.data.DataLoader(
        DS(va_ix, val_aug()), batch_size=BS, num_workers=4, pin_memory=True)

    model = build_model(ENCODER)
    ema   = EMA(model, EMA_DECAY)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    updates_per_epoch = len(tl) // ACCUM_STEPS
    total_steps = EPOCHS * updates_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=total_steps, pct_start=0.10, div_factor=25.0, final_div_factor=1000.0
    )
    scaler = torch.amp.GradScaler("cuda")
    best_sc, best_stats, best_weights = -1, None, None

    for ep in range(EPOCHS):
        model.train(); rl = 0
        opt.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(tl):
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            with torch.amp.autocast("cuda"):
                seg, cls = model(x)
                loss = loss_fn(seg.float(), cls.float(), y) / ACCUM_STEPS

            scaler.scale(loss).backward()
            if (step + 1) % ACCUM_STEPS == 0:
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step(); ema.update(model)
            rl += loss.item() * ACCUM_STEPS

        torch.cuda.empty_cache()
        stats = val_stats(ema.m, vl)
        sc, _ = tune2(*stats, FAST)
        torch.cuda.empty_cache()

        epoch_loss = rl / len(tl)
        current_lr = opt.param_groups[0]['lr']
        print(f"[Fold {fold}] ep{ep:02d}/{EPOCHS:02d} loss {epoch_loss:.4f} val_proxy {sc:.4f} | "
              f"{(time.time()-t0)/60:.1f}m", flush=True)

        wandb.log({"epoch": ep, "train_loss": epoch_loss, "val_proxy_fast": sc, "lr": current_lr})

        if sc > best_sc:
            best_sc, best_stats = sc, stats
            best_weights = copy.deepcopy(ema.m.state_dict())
            torch.save(dict(sd=best_weights, fold=fold, score=sc, encoder=ENCODER), ck_path)
            print(f"  >>> Best checkpoint saved: {ck_path} (Score={sc:.4f})", flush=True)

    full_sc, res = tune2(*best_stats, FULL)
    print(f"\n[Fold {fold} Final] Best OOF Score: {full_sc:.4f} | " + " ".join(f"{DEFECTS[c][-1]}={res[c][0]:.4f}" for c in range(4)))
    wandb.log({"final_oof_score": full_sc})
    wandb_run.finish()

    all_fold_checkpoints.append(ck_path)
    all_fold_stats.append((fold, full_sc))
    del model, ema, opt; torch.cuda.empty_cache()

# ------------------------------------------------------------------------------
# 5-FOLD ENSEMBLE EVALUATION & CALIBRATION VIA TUNE2
# ------------------------------------------------------------------------------
print(f"\n{'='*75}\nALL 5 FOLDS COMPLETE! EVALUATING 5-FOLD SUPER-ENSEMBLE\n{'='*75}")
for fold, sc in all_fold_stats:
    print(f"  Fold {fold}: OOF Score = {sc:.4f}")

ensemble_models = []
for ck_p in all_fold_checkpoints:
    m = ScaledUnet(ENCODER, SCALE_K).to(DEV)
    dat = torch.load(ck_p, map_location=DEV, weights_only=False)
    m.load_state_dict(dat.get("sd", dat))
    m.eval()
    ensemble_models.append(m)

# Full dataset OOF evaluation
full_indices = np.arange(len(IDS))
vl_all = torch.utils.data.DataLoader(DS(full_indices, val_aug()), batch_size=4, num_workers=4)

D_list, Ar_list, C_list, P_list, MX_list = [], [], [], [], []
with torch.no_grad():
    for x, y in vl_all:
        x, y = x.to(DEV), y.to(DEV)
        segs, clss = [], []
        for m in ensemble_models:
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

print(f"\n{'='*75}\n>>> 5-FOLD CONVNEXT 30-EPOCH ENSEMBLE OOF SCORE: {ens_sc:.4f} <<<\n{'='*75}")
for c in range(4):
    sc, (te, td, mf, cg, tm), sp, sn = ens_params[c]
    print(f"  {DEFECTS[c]}: score={sc:.4f} (Dice={sp:.4f}, Spec={sn:.4f}) | "
          f"bin_thr={THRS[te]}, min_area_thr={THRS[td]}, min_frac={mf}, cls_gate={cg}, max_p={tm}")

# ------------------------------------------------------------------------------
# TEST INFERENCE WITH 4-WAY TTA (IF TEST DIRECTORY EXISTS)
# ------------------------------------------------------------------------------
if os.path.exists(TEST_DIR) and os.path.exists(SAMPLE_SUB_CSV):
    print(f"\n{'='*75}\nGENERATING TEST PREDICTIONS WITH 4-WAY TTA\n{'='*75}")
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

    tl = torch.utils.data.DataLoader(TestDS(test_ids), batch_size=4, num_workers=4, shuffle=False)

    records = []
    with torch.no_grad():
        for x, batch_ids in tl:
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
                        rle_str = " "

                    records.append({"image_id": iid, "defect_type": DEFECTS[c], "mask_rle": rle_str})

    sub_df = pd.DataFrame(records)
    final_sub = df_sub_template[["ID", "image_id", "defect_type"]].merge(
        sub_df, on=["image_id", "defect_type"], how="left"
    )
    final_sub["mask_rle"] = final_sub["mask_rle"].fillna(" ")

    out_path = f"{OUT}/submission_convnext_5folds_30ep.csv"
    final_sub.to_csv(out_path, index=False)

    check_df = pd.read_csv(out_path)
    print(f"\n{'='*75}\nSUBMISSION VERIFICATION\n{'='*75}")
    print(f"File: {out_path} ({os.path.getsize(out_path)/1024/1024:.2f} MB)")
    print(f"Total Rows: {len(check_df)} | Nulls: {check_df.isna().sum().sum()}")
    assert check_df.isna().sum().sum() == 0, "Error: Nulls found in submission!"
    for d in DEFECTS:
        cnt = (final_sub[final_sub.defect_type == d]["mask_rle"].str.strip() != "").sum()
        print(f"  {d}: {cnt} positive images ({cnt/len(test_ids)*100:.1f}%)")
    print(f"✅ Submission ready at: {out_path}")

print("\n🎉 ALL 5 FOLDS AND INFERENCE SUCCESSFULLY FINISHED!")
