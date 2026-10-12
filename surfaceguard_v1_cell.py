# SurfaceGuard AI - v1 baseline pipeline
# Settings: GPU on, Internet on. Kaggle secret: WANDB_API_KEY.
import subprocess
subprocess.run("pip install -q segmentation-models-pytorch albumentations wandb", shell=True)

import os, glob, json, random, warnings
import cv2, numpy as np, pandas as pd, torch, torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")

# ------------------------------ CONFIG ------------------------------
ROOT = "/kaggle/input/competitions/industrial-surface-defect-detection/public"
TRAIN_DIR, TEST_DIR = f"{ROOT}/train", f"{ROOT}/test"
TRAIN_CSV, SAMPLE_SUB = f"{ROOT}/train.csv", f"{ROOT}/sample_submission.csv"
OUT = "/kaggle/working"
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]

EPOCHS = 30
PATIENCE = 10
BS, LR = 16, 3e-4
HOLDOUT_FOLD, N_FOLDS = 0, 5
MODELS = [("Unet", "efficientnet-b3"), ("UnetPlusPlus", "resnext50_32x4d"), ("Unet", "resnet34")]
SCRATCH_MODEL = ("Unet", "resnet18")
WANDB_PROJECT = "YOURROLLNO-t32026"

THRS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
MIN_FRACS = [1e-5, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2]
CLS_THRS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

DEV = "cuda" if torch.cuda.is_available() else "cpu"
def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all()

df = pd.read_csv(TRAIN_CSV)
df["mask_rle"] = df["mask_rle"].fillna("")
df["pos"] = df["mask_rle"].str.strip() != ""
im0 = cv2.imread(f"{TRAIN_DIR}/{df.image_id.iloc[0]}.jpg"); H0, W0 = im0.shape[:2]
s = min(1.0, 800 / max(H0, W0))
IMG_H, IMG_W = max(32, int(round(H0 * s / 32)) * 32), max(32, int(round(W0 * s / 32)) * 32)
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

def train_aug():
    return A.Compose([A.Resize(IMG_H, IMG_W), A.HorizontalFlip(), A.VerticalFlip(),
        A.ShiftScaleRotate(0.1, 0.15, 10, border_mode=cv2.BORDER_REFLECT, p=0.5),
        A.RandomBrightnessContrast(0.2, 0.2, p=0.5), A.GaussNoise(p=0.2),
        A.Normalize(), ToTensorV2(transpose_mask=True)])

def val_aug():
    return A.Compose([A.Resize(IMG_H, IMG_W), A.Normalize(), ToTensorV2(transpose_mask=True)])

class SegDS(torch.utils.data.Dataset):
    def __init__(self, ids, rles, img_dir, aug):
        self.ids, self.rles, self.dir, self.aug = ids, rles, img_dir, aug
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        iid = self.ids[i]; img = read_img(f"{self.dir}/{iid}.jpg"); h, w = img.shape[:2]
        if self.rles is None:
            return self.aug(image=img)["image"], torch.tensor([h, w])
        m = np.stack([rle_decode(r, (h, w)) for r in self.rles[iid]], -1)
        o = self.aug(image=img, mask=m)
        return o["image"], o["mask"].float()

rles = {}
for iid, g in df.groupby("image_id"):
    d = dict(zip(g.defect_type, g.mask_rle)); rles[iid] = [d.get(k, "") for k in DEFECTS]
IDS = np.array(sorted(rles))
LAB = np.array([[int(bool(r.strip())) for r in rles[i]] for i in IDS])
STRAT = ["".join(map(str, l)) for l in LAB]
TR_IX, VA_IX = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(IDS, STRAT))[HOLDOUT_FOLD]

def loader(ix, aug, shuffle):
    return torch.utils.data.DataLoader(SegDS(IDS[ix], rles, TRAIN_DIR, aug), BS, shuffle=shuffle,
                                       num_workers=4, pin_memory=True, drop_last=shuffle)

def build(arch, encoder, pretrained=True):
    return getattr(smp, arch)(encoder, encoder_weights="imagenet" if pretrained else None,
                              classes=4, aux_params=dict(classes=4, dropout=0.2))

dice_loss = smp.losses.DiceLoss("multilabel", from_logits=True)
def loss_fn(seg, cls, y):
    lab = (y.sum((2, 3)) > 0).float()
    return 0.5 * F.binary_cross_entropy_with_logits(seg, y) + 0.5 * dice_loss(seg, y) \
         + 0.2 * F.binary_cross_entropy_with_logits(cls, lab)

@torch.no_grad()
def predict(model, x, tta=True):
    seg, cls = model(x); seg, cls, n = seg.sigmoid(), cls.sigmoid(), 1
    if tta:
        for dims in ([-1], [-2], [-1, -2]):
            s_, c_ = model(x.flip(dims)); seg, cls, n = seg + s_.flip(dims).sigmoid(), cls + c_.sigmoid(), n + 1
    return seg / n, cls / n

@torch.no_grad()
def val_stats(models, vloader, tta):
    D, Ar, C, P = [], [], [], []
    for m in models: m.eval()
    for x, y in vloader:
        x, y = x.to(DEV), y.to(DEV)
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            res = [predict(m, x, tta) for m in models]
        seg = torch.stack([r[0].float() for r in res]).mean(0)
        cls = torch.stack([r[1].float() for r in res]).mean(0)
        ys = y.sum((2, 3)); hw = y.shape[2] * y.shape[3]; d, a = [], []
        for t in THRS:
            p = (seg > t).float(); ps = p.sum((2, 3))
            d.append(2 * (p * y).sum((2, 3)) / (ps + ys + 1e-7)); a.append(ps / hw)
        D.append(torch.stack(d, -1).cpu()); Ar.append(torch.stack(a, -1).cpu())
        C.append(cls.cpu()); P.append((ys > 0).cpu())
    return [torch.cat(v).numpy() for v in (D, Ar, C, P)]

def tune(D, Ar, C, P):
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
        best.append(b[1]); tot += b[0] / 4; rep.append((DEFECTS[c], b[1], round(b[2], 4), round(b[3], 4)))
    return best, tot, rep
