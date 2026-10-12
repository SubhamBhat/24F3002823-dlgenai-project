# SurfaceGuard v8 - set RUN below. "post2": NO training (~25 min), learned per-image mask-extent selection. "lightaug": trains ONE model (~1.4 h) to test lighter augmentation.
# Needs the checkpoints (ck_*.pth) of your previous run attached as Input.
RUN = "post2"  # "post2" or "lightaug"

# GPU T4 x2, Internet ON. Each model trains in its own process (memory-leak / crash proof).
import subprocess, sys, os, time
subprocess.run("pip install -q segmentation-models-pytorch albumentations wandb psutil", shell=True)

SRC = r'''
import sys, subprocess
import os, glob, json, random, time, shutil, copy, warnings
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain download path (xet downloads sometimes hang/fail)
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
from concurrent.futures import ThreadPoolExecutor
import psutil, cv2, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")

T0 = float(os.environ.get("SG_T0", time.time()))  # shared start time across worker processes

# ------------------------------ CONFIG ------------------------------
ROOT = "/kaggle/input/competitions/industrial-surface-defect-detection/public"
TRAIN_DIR, TEST_DIR = f"{ROOT}/train", f"{ROOT}/test"
TRAIN_CSV, SAMPLE_SUB = f"{ROOT}/train.csv", f"{ROOT}/sample_submission.csv"
OUT = "/kaggle/working"
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]

N_FOLDS = 5
# training plan = priority order of (fold, arch, encoder). The time guard drops whatever does not fit.
# EfficientNet-B3 is ~2x faster than UNet++/ResNeXt50, so all 5 folds of it come first; UNet++ folds are extras.
# arch labels: "Unet" = base model (128x800 input)
#              "UnetHR" = same net, image upscaled 2x vertically inside the model (256x800), output pooled back to 128x800
#              "UnetHRPL" = HR model trained on train-fold + the TEST images with pseudo-labels from the current ensemble
#                           (adapts to the test distribution, whose defect rates are 2-4x the train rates) + oversampling of defect_a/b
# Models whose checkpoint already exists (attach your previous notebook output as Input) are skipped.
RUN = os.environ.get("SG_RUN", "post2")
PLAN = [(0, "UnetLA", "resnext50_32x4d")] if RUN == "lightaug" else []  # "LA" = light augmentation (flips + mild brightness only)
MIN_S2 = 60          # minimum number of detected positives needed to fit the stage-2 extent model of a class
N_MODELS = 15
OS_A, OS_B = 1.0, 2.0  # sampling weight = 1 + OS_A*[has defect_a] + OS_B*[has defect_b] for TRAIN images of PL models (b is only 2.7% of train)
PL_WORSE_STOP = 0.003  # stop the PL family if the first PL fold is worse than the same fold's HR model by more than this
# smoke test: PLAN = PLAN[:1]; EPOCHS = 2
EPOCHS, PATIENCE = 30, 10
N_GPU = torch.cuda.device_count()
BS = 16 * max(1, N_GPU)  # total batch (split across GPUs by DataParallel)
LR, EMA_DECAY = 4e-4, 0.999
TIME_BUDGET_H = 9.5  # do not START a new model if it would not finish inside this many hours
WANDB_PROJECT = "YOURROLLNO-t32026"  # <- your W&B project name

THRS = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8]
MIN_FRACS = [1e-5, 1e-4, 3e-4, 6e-4, 1e-3, 2e-3, 4e-3, 8e-3]
CLS_THRS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

DEV = "cuda" if torch.cuda.is_available() else "cpu"
def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all()
def elapsed_h(): return (time.time() - T0) / 3600

# ------------------------------ inspect ------------------------------
df = pd.read_csv(TRAIN_CSV)
df["mask_rle"] = df["mask_rle"].fillna("")
df["pos"] = df["mask_rle"].str.strip() != ""
print(df.groupby("defect_type").pos.agg(["mean", "sum"]))
print("image sizes in train.csv:\n", df[["width", "height"]].drop_duplicates())
im0 = cv2.imread(f"{TRAIN_DIR}/{df.image_id.iloc[0]}.jpg"); H0, W0 = im0.shape[:2]
IMG_H, IMG_W = H0, W0
starts = [int(r.split()[0]) for r in df.mask_rle if r.strip()]
RLE_START = 0 if min(starts) == 0 else 1
print(f"GPUs {N_GPU} | image {H0}x{W0} | RLE_START {RLE_START} | batch {BS}")

# ------------------------------ RLE (column-major) ------------------------------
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

# ------------------------------ cache everything in RAM (uint8) ------------------------------
def read_img(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

rles = {}
for iid, g in df.groupby("image_id"):
    d = dict(zip(g.defect_type, g.mask_rle)); rles[iid] = [d.get(k, "") for k in DEFECTS]
IDS = np.array(sorted(rles))
LAB = np.array([[int(bool(r.strip())) for r in rles[i]] for i in IDS])
STRAT = ["".join(map(str, l)) for l in LAB]
SPLITS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(IDS, STRAT))  # same split as v1

t = time.time()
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
IMGS = np.load(FI, mmap_mode="r"); MASKS = np.load(FM, mmap_mode="r")  # disk-backed, shared by all workers
print(f"cache ready: {len(IDS)} images + masks in {time.time()-t:.0f}s (memory-mapped from {CACHE})")

SUBDF = pd.read_csv(SAMPLE_SUB); TEST_IDS = SUBDF.image_id.unique()
TFI = f"{CACHE}/test_imgs.npy"; PLF = f"{OUT}/pl_masks_packed.npy"
def ensure_test_cache():
    if not os.path.exists(TFI + ".done"):
        _t = np.lib.format.open_memmap(TFI, mode="w+", dtype=np.uint8, shape=(len(TEST_IDS), H0, W0, 3))
        def _lt(i):
            im_ = read_img(f"{TEST_DIR}/{TEST_IDS[i]}.jpg")
            assert im_.shape[:2] == (H0, W0), f"test image {TEST_IDS[i]} has size {im_.shape[:2]}, expected {(H0, W0)}"
            _t[i] = im_
        with ThreadPoolExecutor(8) as ex: list(ex.map(_lt, range(len(TEST_IDS))))
        _t.flush(); del _t; open(TFI + ".done", "w").close()

def parse_arch(arch):
    pl = la = hr = False; a_ = arch
    if a_.endswith("PL"): pl = True; a_ = a_[:-2]
    if a_.endswith("LA"): la = True; a_ = a_[:-2]
    if a_.endswith("HR"): hr = True; a_ = a_[:-2]
    return a_, hr, pl, la

def group_of(path):
    n = os.path.basename(path)
    return 3 if "LA-" in n else (2 if "HRPL-" in n else (1 if "HR-" in n else 0))

# ------------------------------ dataset / augmentation ------------------------------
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
        o = self.aug(image=np.array(IMGS[j]), mask=np.array(MASKS[j]))  # copy out of the memmap (writable)
        return o["image"], o["mask"].float()

class PLDS(torch.utils.data.Dataset):
    """test images + pseudo-label masks (bit-packed) produced by the current ensemble"""
    def __init__(self, aug):
        self.aug = aug
        self.ti = np.load(TFI, mmap_mode="r"); self.pk = np.load(PLF, mmap_mode="r")
    def __len__(self): return len(self.ti)
    def __getitem__(self, i):
        m = np.unpackbits(np.array(self.pk[i]))[:H0 * W0 * 4].reshape(H0, W0, 4)
        o = self.aug(image=np.array(self.ti[i]), mask=m)
        return o["image"], o["mask"].float()

class TestDS(torch.utils.data.Dataset):
    def __init__(self, ids):
        self.ids, self.aug = ids, val_aug()
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        img = read_img(f"{TEST_DIR}/{self.ids[i]}.jpg"); h, w = img.shape[:2]
        return self.aug(image=img)["image"], torch.tensor([h, w])

# ------------------------------ model / loss / EMA ------------------------------
class VScale(nn.Module):
    def __init__(self, m, k):
        super().__init__(); self.m, self.k = m, k
    def forward(self, x):
        x = F.interpolate(x, scale_factor=(self.k, 1), mode="bilinear", align_corners=False)
        seg, cls = self.m(x)
        return F.avg_pool2d(seg, (self.k, 1)), cls

def build(arch, encoder, pretrained=True):
    for k in range(3):  # retry: pretrained-weight downloads can fail transiently
        try:
            base_name, hr = parse_arch(arch)[:2]
            m = getattr(smp, base_name)(encoder, encoder_weights="imagenet" if pretrained else None,
                                        classes=4, aux_params=dict(classes=4, dropout=0.2))
            return VScale(m, 2) if hr else m
        except Exception as ex:
            print(f"build {arch}-{encoder} failed (try {k+1}/3): {repr(ex)[:300]}"); time.sleep(10 * (k + 1))
    raise RuntimeError("could not build model (weight download failing?) - check Internet is ON")

dice_batch = smp.losses.DiceLoss("multilabel", from_logits=True)
def loss_fn(seg, cls, y):
    bce = F.binary_cross_entropy_with_logits(seg, y)
    p = seg.sigmoid()
    ys = y.sum((2, 3)); pos = (ys > 0).float()
    d_img = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + ys + 1)
    d_pos = (d_img * pos).sum() / pos.sum().clamp(min=1)
    return 0.4 * bce + 0.3 * d_pos + 0.3 * dice_batch(seg, y) + 0.2 * F.binary_cross_entropy_with_logits(cls, pos)

class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval(); self.decay, self.n = decay, 0
        for p in self.m.parameters(): p.requires_grad_(False)
    @torch.no_grad()
    def update(self, model):
        self.n += 1; d = min(self.decay, (1 + self.n) / (10 + self.n))
        msd = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])

@torch.no_grad()
def predict(model, x, tta=True):
    seg, cls = model(x); seg, cls, n = seg.sigmoid(), cls.sigmoid(), 1
    if tta:
        for dims in ([-1], [-2], [-1, -2]):
            s_, c_ = model(x.flip(dims)); seg, cls, n = seg + s_.flip(dims).sigmoid(), cls + c_.sigmoid(), n + 1
    return seg / n, cls / n

def ens_predict(models, x, tta):
    # models = [(model, group)]; average inside each group (base / hi-res / pseudo-label), then equally across groups
    gs, gc_, gn = {}, {}, {}
    for m, g in models:
        s_, c_ = predict(m, x, tta); s_, c_ = s_.float(), c_.float()
        gs[g] = gs.get(g, 0) + s_; gc_[g] = gc_.get(g, 0) + c_; gn[g] = gn.get(g, 1) + 1
    return sum(gs[g] / gn[g] for g in gs) / len(gs), sum(gc_[g] / gn[g] for g in gc_) / len(gc_)

# ------------------------------ holdout statistics + tuning ------------------------------
@torch.no_grad()
def val_stats(models, vloader, tta):
    D, Ar, C, P = [], [], [], []
    for m, _ in models: m.eval()
    for x, y in vloader:
        x, y = x.to(DEV), y.to(DEV)
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            seg, cls = ens_predict(models, x, tta)
        ys = y.sum((2, 3)); hw = y.shape[2] * y.shape[3]; d, a = [], []
        for t_ in THRS:
            p = (seg > t_).float(); ps = p.sum((2, 3))
            d.append(2 * (p * y).sum((2, 3)) / (ps + ys + 1e-7)); a.append(ps / hw)
        D.append(torch.stack(d, -1).cpu()); Ar.append(torch.stack(a, -1).cpu())
        C.append(cls.cpu()); P.append((ys > 0).cpu())
    return [torch.cat(v).numpy() for v in (D, Ar, C, P)]

def tune(D, Ar, C, P):
    # per class: (thr, min_frac, cls_gate) maximising proxy = 0.7*mean pos-dice + 0.3*neg-empty-rate
    best, tot, rep = [], 0, []
    for c in range(4):
        pos = P[:, c]; b = (-1, None, 0, 0)
        for ti in range(len(THRS)):
            for mf in MIN_FRACS:
                for cg in CLS_THRS:
                    keep = (Ar[:, c, ti] >= mf) & (C[:, c] >= cg)
                    sp = (D[pos, c, ti] * keep[pos]).mean() if pos.any() else 0.0
                    sn = (~keep[~pos]).mean() if (~pos).any() else 1.0
                    sc = 0.7 * sp + 0.3 * sn
                    if sc > b[0]: b = (sc, (THRS[ti], mf, cg), sp, sn)
        best.append(b[1]); tot += b[0] / 4; rep.append((DEFECTS[c], b[1], round(float(b[2]), 4), round(float(b[3]), 4)))
    return best, tot, rep

def ckpt_path(arch, enc, fold): return f"{OUT}/ck_{arch}-{enc}-f{fold}.pth"

def import_previous():
    v1 = {"Unet-efficientnet-b3-pre": ("Unet", "efficientnet-b3"), "UnetPlusPlus-resnext50_32x4d-pre": ("UnetPlusPlus", "resnext50_32x4d")}
    pats = ["/kaggle/input/*/", "/kaggle/input/*/*/", "/kaggle/input/*/*/*/"]
    for pat in pats:
        for p in glob.glob(pat + "ck_*.pth") + glob.glob(pat + "ck_*.pth.part"):
            base = os.path.basename(p); is_part = base.endswith(".part"); core = base[:-5] if is_part else base
            n = core[3:-4]
            if n in v1: dst = ckpt_path(*v1[n], 0)
            elif n.rsplit("-f", 1)[-1].isdigit(): dst = f"{OUT}/{core}"
            else: continue
            if os.path.exists(dst): continue
            try:
                if os.path.isdir(p):
                    import zipfile
                    root = os.path.dirname(p)
                    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
                        for dp, _, fns in os.walk(p):
                            for f_ in fns:
                                full = os.path.join(dp, f_); z.write(full, os.path.relpath(full, root))
                else:
                    shutil.copy(p, dst)
                c_ = torch.load(dst, map_location="cpu", weights_only=False)
                print(f"reusing {'PARTIAL ' if is_part else ''}checkpoint {os.path.basename(dst)} (arch {c_['arch']}-{c_['encoder']}, saved score {c_['score']:.4f})")
                del c_
            except Exception as ex:
                print("!! could not reuse", p, "->", repr(ex)[:300])
                if os.path.exists(dst): os.remove(dst)

ENC_FALLBACK = {"efficientnet-b3": "resnext50_32x4d"}
ENC_MAP = {}
def preflight():
    m = {}
    for a_, e_ in sorted({(a, e) for _, a, e in PLAN}):
        try:
            _m = build(a_, e_, True); del _m; print(f"preflight {a_}-{e_}: OK")
        except Exception as ex:
            print(f"preflight {a_}-{e_}: FAILED -> {repr(ex)[:300]}")
            if e_ in ENC_FALLBACK: m[e_] = ENC_FALLBACK[e_]; print(f" using fallback encoder {ENC_FALLBACK[e_]} for {e_}")
    return m

def train_model(arch, enc_plan, fold):
    enc = ENC_MAP.get(enc_plan, enc_plan)
    path = ckpt_path(arch, enc_plan, fold); name = f"{arch}-{enc}-f{fold}"
    if os.path.exists(path):
        print("skip (exists):", path); return path
    seed_all(42 + fold)
    tr_ix, va_ix = SPLITS[fold]
    use_dp = N_GPU > 1 and "efficientnet" not in enc
    bs = 16 * (N_GPU if use_dp else 1)
    is_pl = parse_arch(arch)[2]; is_la = parse_arch(arch)[3]
    if is_pl:
        ds_ = torch.utils.data.ConcatDataset([CachedDS(tr_ix, train_aug(is_la)), PLDS(train_aug(is_la))])
        w_ = np.ones(len(ds_)); yl = LAB[tr_ix]; w_[:len(tr_ix)] = 1 + OS_A * yl[:, 0] + OS_B * yl[:, 1]
        smp_ = torch.utils.data.WeightedRandomSampler(torch.tensor(w_, dtype=torch.double), num_samples=len(tr_ix), replacement=True)
        tl = torch.utils.data.DataLoader(ds_, bs, sampler=smp_, num_workers=4, pin_memory=False, drop_last=True, timeout=300)
    else:
        tl = torch.utils.data.DataLoader(CachedDS(tr_ix, train_aug(is_la)), bs, shuffle=True, num_workers=4, pin_memory=False, drop_last=True, timeout=300)
    vl = torch.utils.data.DataLoader(CachedDS(va_ix, val_aug()), bs, shuffle=False, num_workers=0)
    base = build(arch, enc, True).to(DEV)
    net = nn.DataParallel(base) if use_dp else base
    print(f"[{name}] data parallel: {use_dp} | batch {bs} | {len(tl)} steps/epoch", flush=True)
    ema = EMA(base, EMA_DECAY)
    opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * len(tl), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    import wandb, gc
    try:
        from kaggle_secrets import UserSecretsClient
        wandb.login(key=UserSecretsClient().get_secret("WANDB_API_KEY")); WB_MODE = "online"
    except Exception:
        print("W&B disabled (no WANDB_API_KEY secret) - add it, the course requires W&B runs!"); WB_MODE = "disabled"
    wandb.init(project=WANDB_PROJECT, name=name, mode=WB_MODE, reinit=True, config=dict(arch=arch, encoder=enc, fold=fold, epochs=EPOCHS, lr=LR, bs=bs, loss="bce+imgdice+batchdice+cls", ema=EMA_DECAY))
    best, bad = -1, 0
    for ep in range(EPOCHS):
        net.train(); run = 0; t_ep = time.time()
        for si, (x, y) in enumerate(tl):
            if ep == 0 and si % 20 == 0:
                print(f"[{name}] ep0 step {si}/{len(tl)} | {time.time()-t_ep:.0f}s", flush=True)
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                seg, cls = net(x)
                loss = loss_fn(seg.float(), cls.float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            ema.update(base); run += loss.item()
        score = tune(*val_stats([(ema.m, 0)], vl, tta=False))[1]
        wandb.log(dict(epoch=ep, train_loss=run / len(tl), val_proxy_score=score))
        print(f"[{name}] ep{ep:02d} loss {run/len(tl):.4f} val_proxy(EMA) {score:.4f} | {elapsed_h():.2f}h | RAM used {psutil.virtual_memory().used/1e9:.1f}GB", flush=True)
        gc.collect()
        if score > best:
            best, bad = score, 0
            torch.save(dict(sd=ema.m.state_dict(), arch=arch, encoder=enc, fold=fold, score=score), path + ".part")
        else:
            bad += 1
            if bad >= PATIENCE: print("early stop"); break
    os.replace(path + ".part", path)
    wandb.log(dict(best_val_proxy=best)); wandb.finish()
    print(f"[{name}] best proxy {best:.4f}")
    return path

def load_one(p):
    c = torch.load(p, map_location=DEV, weights_only=False)
    m = build(c["arch"], c["encoder"], False).to(DEV); m.load_state_dict(c["sd"]); return m.eval()

def tune_ensemble(groups_allowed=(0, 1, 2, 3)):
    fold_models = {}
    for f in range(N_FOLDS):
        for p in sorted(glob.glob(f"{OUT}/ck_*-f{f}.pth")):
            if group_of(p) in groups_allowed:
                fold_models.setdefault(f, {})[group_of(p)] = p
    cache = {}
    def stats(f, S):
        gs = tuple(sorted(g for g in fold_models[f] if g in S))
        if not gs: return None
        if (f, gs) not in cache:
            ms = [(load_one(fold_models[f][g]), g) for g in gs]
            vl = torch.utils.data.DataLoader(CachedDS(SPLITS[f][1], val_aug()), BS, num_workers=0)
            cache[(f, gs)] = val_stats(ms, vl, tta=True); del ms; torch.cuda.empty_cache()
        return cache[(f, gs)]
    cat = lambda L: [np.concatenate([x[i] for x in L]) for i in range(4)]
    present = sorted({g for d in fold_models.values() for g in d})
    assert present, "no checkpoints found"
    S = {present[0]}
    for f in sorted(fold_models):
        print(f"fold {f}: groups {sorted(fold_models[f])} | holdout proxy of the group(s) alone:", {g: round(tune(*stats(f, {g}))[1], 4) for g in sorted(fold_models[f])})
    for g in present[1:]:
        fs = [f for f in fold_models if g in fold_models[f] and any(h in S for h in fold_models[f])]
        if not fs: continue
        sb_ = tune(*cat([stats(f, S) for f in fs]))[1]; sa_ = tune(*cat([stats(f, S | {g}) for f in fs]))[1]
        ok = sa_ > sb_ + 0.002
        print(f"group {g} ({['base', 'hi-res', 'pseudo-label', 'light-aug'][g]}) on folds {fs}: {sorted(S)} {sb_:.4f} -> {sorted(S | {g})} {sa_:.4f} => {'ADD' if ok else 'skip'}")
        if ok: S = S | {g}
    st = [x for x in (stats(f, S) for f in sorted(fold_models)) if x is not None]
    D, Ar, C, P = cat(st)
    params, score, rep = tune(D, Ar, C, P)
    paths = sorted(p for f in fold_models for g, p in fold_models[f].items() if g in S)
    return params, score, rep, S, (D, Ar, C, P), paths

def iter_test(models, thr, minf, cg):
    dl = torch.utils.data.DataLoader(TestDS(TEST_IDS), BS, num_workers=4)
    k = 0
    with torch.no_grad():
        for x, hw in dl:
            x = x.to(DEV)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                seg, cls = ens_predict(models, x, True)
            for b in range(seg.shape[0]):
                h, w = int(hw[b, 0]), int(hw[b, 1]); sb = seg[b:b + 1]
                if (h, w) != tuple(sb.shape[-2:]):
                    sb = F.interpolate(sb, (h, w), mode="bilinear", align_corners=False)
                ms = []
                for c in range(4):
                    m_ = sb[0, c] > thr[c]
                    keep = m_.any().item() and m_.float().mean().item() >= minf[c] and cls[b, c].item() >= cg[c]
                    ms.append(m_.cpu().numpy().astype(np.uint8) if keep else None)
                yield k, ms
                k += 1

def final_stage():
    params, score, rep, S, (D, Ar, C, P), paths = tune_ensemble()
    print(f"OUT-OF-FOLD ensemble proxy over {len(P)} images: {score:.4f} (groups used: {sorted(S)})")
    for r in rep: print(" ", r)
    from sklearn.metrics import roc_auc_score
    print("diagnostics - where is the score lost?")
    for c, (nm, (t_, mf_, cg_), _, _) in enumerate(rep):
        ti = THRS.index(t_); pos = P[:, c]; keep = (Ar[:, c, ti] >= mf_) & (C[:, c] >= cg_)
        eff = D[pos, c, ti] * keep[pos]; found = eff >= 0.05
        print(f" {nm}: classifier AUC {roc_auc_score(pos, C[:, c]):.3f} | positives missed {1-found.mean():.0%} | mean Dice when found {eff[found].mean():.3f}")
    json.dump(dict(params=params, score=float(score), groups=sorted(S)), open(f"{OUT}/ens_params.json", "w"))
    thr, minf, cg = [p[0] for p in params], [p[1] for p in params], [p[2] for p in params]
    print("test ensemble:", len(paths), "models, per group:", {g: sum(group_of(p) == g for p in paths) for g in sorted(S)})
    models = [(load_one(p), group_of(p)) for p in paths]
    out = {}
    for k, ms in iter_test(models, thr, minf, cg):
        for c, d in enumerate(DEFECTS):
            out[(TEST_IDS[k], d)] = rle_encode(ms[c]) if ms[c] is not None else " "
    sub = pd.read_csv(SAMPLE_SUB)
    sub["mask_rle"] = [out[(i, d)] for i, d in zip(sub.image_id, sub.defect_type)]
    sub.to_csv(f"{OUT}/submission.csv", index=False)
    ne = sub.assign(nonempty=sub.mask_rle.str.strip() != "").groupby("defect_type").nonempty.mean()
    print("rows:", len(sub), "(sample:", len(pd.read_csv(SAMPLE_SUB)), ")")
    print(pd.DataFrame({"test_nonempty_rate": ne, "train_positive_rate": df.groupby("defect_type").pos.mean()}))
    print(f"total time {elapsed_h():.2f}h")

def make_pseudo_labels():
    ensure_test_cache()
    params, score, rep, S, _, paths = tune_ensemble(groups_allowed=(0, 1))
    print(f"pseudo-label teacher: {len(paths)} models, groups {sorted(S)}, OOF proxy {score:.4f}")
    thr, minf, cg = [p[0] for p in params], [p[1] for p in params], [p[2] for p in params]
    models = [(load_one(p), group_of(p)) for p in paths]
    packed = np.zeros((len(TEST_IDS), H0 * W0 * 4 // 8), np.uint8); cnt = np.zeros(4)
    for k, ms in iter_test(models, thr, minf, cg):
        arr = np.zeros((H0, W0, 4), np.uint8)
        for c in range(4):
            if ms[c] is not None: arr[:, :, c] = ms[c]; cnt[c] += 1
        packed[k] = np.packbits(arr.reshape(-1))
    np.save(PLF + ".tmp.npy", packed); os.replace(PLF + ".tmp.npy", PLF)
    print("pseudo-label positive rate per class (a,b,c,d):", np.round(cnt / len(TEST_IDS), 3), "| saved", PLF)

TM = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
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

def feats_np(Ar, C, MX, c):
    o = [k for k in range(4) if k != c]
    return np.column_stack([np.log10(Ar[:, c, :] + 1e-6), MX[:, c], C[:, c], C[:, o], MX[:, o]])

def keep_vec_t(Ar, C, MX, c, prm, ts):
    te, td, mf, cg, tm = prm; idx = np.arange(len(ts))
    return (Ar[:, c, td] >= mf) & (Ar[idx, c, ts] > 0) & (C[:, c] >= cg) & (MX[:, c] >= tm)

def collect_oof():
    fm = {}
    for f in range(N_FOLDS):
        for p in sorted(glob.glob(f"{OUT}/ck_*-f{f}.pth")):
            if group_of(p) in (0, 1):
                fm.setdefault(f, []).append(p)
    assert fm, "no checkpoints found - attach the notebook output that contains the ck_*.pth files"
    print({f: [os.path.basename(p) for p in v] for f, v in fm.items()}, flush=True)
    L, fid = [], []
    for f in sorted(fm):
        ms = [(load_one(p), group_of(p)) for p in fm[f]]
        vl = torch.utils.data.DataLoader(CachedDS(SPLITS[f][1], val_aug()), BS, num_workers=0)
        st = val_stats2(ms, vl, True); L.append(st); fid.append(np.full(len(st[3]), f))
        del ms; torch.cuda.empty_cache(); print(f"fold {f}: holdout stats done", flush=True)
    return fm, [np.concatenate([x[i] for x in L]) for i in range(6)], np.concatenate(fid)

def iter_test3(models, prms, stage2):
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
                    Xc = feats_np(Art, Cb, MXb, c)
                    tsel[:, c] = np.column_stack([m.predict(Xc) for m in stage2[c]]).argmax(1)
            for b in range(B):
                ms = []
                for c in range(4):
                    te, td, mf, cg, tm = prms[c]; ts = tsel[b, c]
                    keep = Art[b, c, td] >= mf and Art[b, c, ts] > 0 and Cb[b, c] >= cg and MXb[b, c] >= tm
                    ms.append((seg[b, c] > THRS[ts]).cpu().numpy().astype(np.uint8) if keep else None)
                yield k, ms
                k += 1

def post2_stage():
    import_previous()
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    fm, (D, Ar, C, P, MX, GA), FID = collect_oof()
    A = (D, Ar, C, P, MX)
    s2, b2 = tune2(*A, decouple=True, use_mx=True)
    prms = [b[1] for b in b2]
    base_sc, base_res = score_with(prms, *A)
    print(f"\n[1] OOF proxy with the fixed-threshold rule: {base_sc:.4f}")
    stage2, new_sc = [None] * 4, []
    for c in range(4):
        pos = P[:, c]; keep = keep_vec(Ar, C, MX, c, prms[c]); X = feats_np(Ar, C, MX, c); trm = keep & pos
        old = base_res[c][0]; new = old
        if trm.sum() >= MIN_S2 * 1.5:
            mk = lambda: HGB(max_iter=80, max_depth=3, learning_rate=0.06, min_samples_leaf=15, l2_regularization=1.0)
            ts = np.full(len(pos), prms[c][0]); ok = True
            for f in sorted(set(FID)):
                trn = trm & (FID != f); tst = FID == f
                if trn.sum() < MIN_S2: ok = False; break
                pr_ = np.column_stack([mk().fit(X[trn], D[trn, c, t]).predict(X[tst]) for t in range(len(THRS))])
                ts[tst] = pr_.argmax(1)
            if ok:
                idx = np.arange(len(pos)); k2 = keep_vec_t(Ar, C, MX, c, prms[c], ts)
                sp2 = (D[idx, c, ts] * k2)[pos].mean(); sn2 = (~k2[~pos]).mean(); new = 0.7 * sp2 + 0.3 * sn2
                print(f" {DEFECTS[c]}: fixed extent {old:.4f} -> learned per-image extent {new:.4f} (cross-validated over folds) "
                      f"| chosen thresholds: {dict(zip(*np.unique([THRS[i] for i in ts[pos & k2]], return_counts=True)))}")
                if new > old + 0.001:
                    stage2[c] = [mk().fit(X[trm], D[trm, c, t]) for t in range(len(THRS))]
                else:
                    new = old
        else:
            print(f" {DEFECTS[c]}: too few detected positives ({int(trm.sum())}) -> fixed extent kept")
        new_sc.append(new)
    sc2 = float(np.mean(new_sc))
    print(f"\n[2] OOF proxy: fixed {base_sc:.4f} -> with learned extent on {sum(m is not None for m in stage2)} class(es): {sc2:.4f} (gain {sc2-base_sc:+.4f})")
    paths = sorted(p for v in fm.values() for p in v)
    models = [(load_one(p), group_of(p)) for p in paths]
    out = {}
    for k, ms in iter_test3(models, prms, stage2):
        for c, d in enumerate(DEFECTS):
            out[(TEST_IDS[k], d)] = rle_encode(ms[c]) if ms[c] is not None else " "
    sub = pd.read_csv(SAMPLE_SUB)
    sub["mask_rle"] = [out[(i, d)] for i, d in zip(sub.image_id, sub.defect_type)]
    sub.to_csv(f"{OUT}/submission.csv", index=False)
    ne = sub.assign(nonempty=sub.mask_rle.str.strip() != "").groupby("defect_type").nonempty.mean()
    print(f"\n[3] submission.csv written ({len(paths)} models). test non-empty rate per class:", dict(ne.round(3)))
    print(f"total time {elapsed_h():.2f}h")

def orchestrate():
    import_previous()
    enc_map = preflight()
    durs = {("Unet", "resnext50_32x4d"): 1.3, ("UnetHR", "resnext50_32x4d"): 1.9, ("UnetHRPL"): 1.95}
    for fold, a, e in PLAN:
        final = ckpt_path(a, e, fold)
        if os.path.exists(final):
            print("already have:", os.path.basename(final)); continue
        est = durs.get((a, e), 0)
        if est and elapsed_h() + 1.05 * est > TIME_BUDGET_H:
            print(f"time budget: skipping fold {fold} {a}-{e} (needs ~{est:.1f}h, used {elapsed_h():.1f}h)"); continue
        t_ = time.time()
        rc = run_stream([sys.executable, "-u", __file__, "train", a, e, enc_map.get(e, e), str(fold)])
    print(f"training stage finished at {elapsed_h():.2f}h -> final stage")
    run_stream([sys.executable, "-u", __file__, "final"])

def run_stream(args):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=dict(os.environ))
    for line in p.stdout: print(line.rstrip("\n"), flush=True)
    return p.wait()

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    if mode == "train":
        _, _, a_, e_plan, e_actual, f_ = sys.argv[:6]
        ENC_MAP[e_plan] = e_actual
        train_model(a_, e_plan, int(f_))
    elif mode == "final":
        final_stage()
    elif mode == "pl":
        make_pseudo_labels()
    elif mode == "post2":
        post2_stage()
    else:
        orchestrate()
'''
open("/kaggle/working/sg.py", "w").write(SRC)
env = dict(os.environ, SG_T0=str(time.time()), SG_RUN=RUN)
proc = subprocess.Popen([sys.executable, "-u", "/kaggle/working/sg.py", "post2" if RUN == "post2" else "main"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
for line in proc.stdout:
    print(line, end="", flush=True)
print("exit code:", proc.wait())
