import os, time, json, random, copy
from datetime import datetime
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from sklearn.model_selection import StratifiedKFold
import wandb

ROOT = os.path.abspath("industrial-surface-defect-detection/public")
TRAIN_CSV = os.path.join(ROOT, "train.csv")
OUT = os.path.abspath("checkpoints_local")
CACHE = os.path.abspath("cache_local")
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
N_FOLDS = 5
DEV = "cuda" if torch.cuda.is_available() else "cpu"

LOG_FILE = "training_overnight.log"
def log_print(msg):
    ts = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
    line = f"{ts} {msg}"
    print(msg, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

THRS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80]
MIN_FRACS = [1e-5, 1e-4, 3e-4, 6e-4, 1e-3, 2e-3, 4e-3, 8e-3]
CLS_THRS = [0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
TM = [0.0, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]

def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

df = pd.read_csv(TRAIN_CSV)
df["mask_rle"] = df["mask_rle"].fillna("")
starts = [int(r.split()[0]) for r in df.mask_rle if r.strip()]
RLE_START = 0 if min(starts) == 0 else 1

def rle_decode(rle, shape=(128, 800)):
    h, w = shape
    flat = np.zeros(h * w, np.uint8)
    if isinstance(rle, str) and rle.strip():
        a = np.array(rle.split(), dtype=np.int64)
        for st, ln in zip(a[0::2] - RLE_START, a[1::2]):
            flat[st:st + ln] = 1
    return flat.reshape(w, h).T

rles = {}
for iid, g in df.groupby("image_id"):
    d = dict(zip(g.defect_type, g.mask_rle))
    rles[iid] = [d.get(k, "") for k in DEFECTS]
IDS = np.array(sorted(rles))
LAB = np.array([[int(bool(r.strip())) for r in rles[i]] for i in IDS])
STRAT = ["".join(map(str, l)) for l in LAB]
SPLITS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(IDS, STRAT))

# Only mmap imgs.npy (3.34 GB) so it stays 100% resident in 7.9 GB RAM without disk thrashing!
IMGS = np.load(os.path.join(CACHE, "imgs.npy"), mmap_mode="r")

def train_aug():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.08, scale_limit=0.12, rotate_limit=10, border_mode=cv2.BORDER_REFLECT, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.GaussNoise(p=0.2),
        A.Normalize(),
        ToTensorV2(transpose_mask=True)
    ])

def val_aug():
    return A.Compose([A.Normalize(), ToTensorV2(transpose_mask=True)])

class FastDS(torch.utils.data.Dataset):
    def __init__(self, ix, aug):
        self.ix, self.aug = ix, aug
    def __len__(self): return len(self.ix)
    def __getitem__(self, i):
        j = self.ix[i]
        iid = IDS[j]
        mk = np.zeros((128, 800, 4), dtype=np.uint8)
        for c in range(4):
            if rles[iid][c]:
                mk[:, :, c] = rle_decode(rles[iid][c], (128, 800))
        o = self.aug(image=np.array(IMGS[j]), mask=mk)
        return o["image"], o["mask"].float()

class DoubleConv(nn.Module):
    '''(Conv2D -> BatchNorm -> ReLU) * 2'''
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class UnetScratch(nn.Module):
    '''Model 1: 4-Stage Custom U-Net with Dual Segmentation & Classification Heads'''
    def __init__(self, in_channels=3, classes=4, base_ch=32):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.inc = DoubleConv(in_channels, c1)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c1, c2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c2, c3))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c3, c4))
        
        self.up1 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(c4, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(c3, c2)
        self.up3 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(c2, c1)
        
        self.seg_head = nn.Conv2d(c1, classes, kernel_size=1)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(c4, classes)
        )

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        cls_logits = self.cls_head(x4)
        u1 = torch.cat([self.up1(x4), x3], dim=1)
        u1 = self.conv1(u1)
        u2 = torch.cat([self.up2(u1), x2], dim=1)
        u2 = self.conv2(u2)
        u3 = torch.cat([self.up3(u2), x1], dim=1)
        u3 = self.conv3(u3)
        return self.seg_head(u3), cls_logits

dice_batch = smp.losses.DiceLoss("multilabel", from_logits=True)
def loss_fn(seg, cls, y):
    bce = F.binary_cross_entropy_with_logits(seg, y)
    p = seg.sigmoid()
    ys = y.sum((2, 3)); pos = (ys > 0).float()
    d_img = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + ys + 1)
    d_pos = (d_img * pos).sum() / pos.sum().clamp(min=1)
    return 0.40 * bce + 0.30 * d_pos + 0.20 * dice_batch(seg, y) + 0.10 * F.binary_cross_entropy_with_logits(cls, pos)

class EMA:
    def __init__(self, model, decay=0.9995):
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
def val_stats_single(model, vloader):
    model.eval()
    D, Ar, C, P, MX = [], [], [], [], []
    for x, y in vloader:
        x, y = x.to(DEV), y.to(DEV)
        with torch.amp.autocast("cuda", enabled=DEV == "cuda"):
            seg, cls = model(x)
            seg, cls = seg.sigmoid(), cls.sigmoid()
        seg = seg.float(); ys = y.sum((2, 3)); hw = y.shape[2] * y.shape[3]; d, a = [], []
        for t_ in THRS:
            p = (seg > t_).float(); ps = p.sum((2, 3))
            d.append(2 * (p * y).sum((2, 3)) / (ps + ys + 1e-7)); a.append(ps / hw)
        D.append(torch.stack(d, -1).cpu()); Ar.append(torch.stack(a, -1).cpu()); C.append(cls.cpu())
        P.append((ys > 0).cpu()); MX.append(seg.amax((2, 3)).cpu())
    return [torch.cat(v).numpy() for v in (D, Ar, C, P, MX)]

def tune2(D, Ar, C, P, MX, decouple=False, use_mx=False):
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
                            sp = float((dpos * keep[pos]).mean()) if pos.any() else 0.0
                            sn = float((~keep[~pos]).mean()) if (~pos).any() else 1.0
                            sc = 0.7 * sp + 0.3 * sn
                            if sc > b[0]: b = (sc, (te, td, mf, cg, tm), sp, sn)
        out.append(b); tot += b[0] / 4
    return tot, out

if __name__ == "__main__":
    seed_all(42)
    fold = 0
    epochs = 10
    lr = 3.5e-4
    name = "UnetScratch-custom-f0"
    ckpt_file = os.path.join(OUT, f"ck_{name}.pth")

    tr_ix, va_ix = SPLITS[fold]
    tl = torch.utils.data.DataLoader(FastDS(tr_ix, train_aug()), batch_size=16, shuffle=True, drop_last=True, pin_memory=True)
    vl = torch.utils.data.DataLoader(FastDS(va_ix, val_aug()), batch_size=16, shuffle=False)

    model = UnetScratch(base_ch=32).to(DEV)
    ema = EMA(model, 0.9995)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tl), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")

    wb_run = wandb.init(
        project="surfaceguard-ai",
        name=name,
        mode="offline",
        reinit="finish_previous",
        config=dict(arch="UnetScratch", encoder="custom_4stage", fold=fold, is_scratch=True, epochs=epochs, lr=lr, effective_bs=16)
    )

    log_print(f"\n==================== Training: {name} ({epochs} epochs) ====================")
    best_score = -1.0
    best_out = None
    history = []

    for ep in range(epochs):
        t0 = time.time()
        model.train()
        run_loss = 0.0
        for step, (x, y) in enumerate(tl):
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=DEV == "cuda"):
                seg, cls = model(x)
                loss = loss_fn(seg.float(), cls.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            run_loss += loss.item()
            if (step + 1) % 200 == 0:
                print(f"  ep{ep:02d} step {step+1}/{len(tl)} loss={run_loss/(step+1):.4f} ({time.time()-t0:.1f}s)", flush=True)

        avg_loss = run_loss / len(tl)
        st = val_stats_single(ema.m, vl)
        score, out = tune2(*st, decouple=False, use_mx=False)
        mean_dice = float(np.mean([b[2] for b in out]))
        mean_spec = float(np.mean([b[3] for b in out]))
        vram = torch.cuda.memory_reserved(0) / 1e9 if DEV == "cuda" else 0.0
        cur_lr = sched.get_last_lr()[0]

        log_print(f"[{name}] ep{ep:02d}/{epochs} loss {avg_loss:.4f} val_proxy(EMA) {score:.4f} "
                  f"(Dice={mean_dice:.4f}, Spec={mean_spec:.4f}) | {time.time()-t0:.0f}s | VRAM {vram:.2f}GB")
        wandb.log(dict(epoch=ep, train_loss=avg_loss, val_proxy=score, fg_dice=mean_dice, specificity=mean_spec, lr=cur_lr, vram_gb=vram))
        history.append(dict(epoch=ep, train_loss=round(avg_loss, 4), val_proxy=round(score, 4), fg_dice=round(mean_dice, 4), specificity=round(mean_spec, 4)))

        if score > best_score:
            best_score = score
            best_out = out
            torch.save(dict(sd=ema.m.state_dict(), arch="UnetScratch", encoder="custom_4stage", fold=fold, is_scratch=True, score=score), ckpt_file)

    log_print(f"[{name}] Completed! Best validation score: {best_score:.4f} -> Saved {os.path.basename(ckpt_file)}")
    wandb.log(dict(best_val_proxy=best_score))
    wandb.finish()

    if os.path.exists("verified_model_metrics.json"):
        with open("verified_model_metrics.json", "r") as f:
            results = json.load(f)
    else:
        results = {}

    dices = [b[2] for b in best_out]
    specs = [b[3] for b in best_out]
    scores = [b[0] for b in best_out]
    results["UnetScratch_custom_f0"] = {
        "combined_score": round(0.7 * float(np.mean(dices)) + 0.3 * float(np.mean(specs)), 4),
        "mean_fg_dice": round(float(np.mean(dices)), 4),
        "mean_specificity": round(float(np.mean(specs)), 4),
        "history": history,
        "per_class": {
            DEFECTS[i]: {
                "score": round(scores[i], 4),
                "dice": round(dices[i], 4),
                "spec": round(specs[i], 4),
                "params": best_out[i][1]
            } for i in range(4)
        }
    }
    with open("verified_model_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Updated verified_model_metrics.json with UnetScratch_custom_f0!")
