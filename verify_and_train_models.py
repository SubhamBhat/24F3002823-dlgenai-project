import os, time, json, random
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

THRS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80]
MIN_FRACS = [1e-5, 1e-4, 3e-4, 6e-4, 1e-3, 2e-3, 4e-3, 8e-3]
CLS_THRS = [0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
TM = [0.0, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]

def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

df = pd.read_csv(TRAIN_CSV)
df["mask_rle"] = df["mask_rle"].fillna("")
rles = {}
for iid, g in df.groupby("image_id"):
    d = dict(zip(g.defect_type, g.mask_rle))
    rles[iid] = [d.get(k, "") for k in DEFECTS]
IDS = np.array(sorted(rles))
LAB = np.array([[int(bool(r.strip())) for r in rles[i]] for i in IDS])
STRAT = ["".join(map(str, l)) for l in LAB]
SPLITS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(IDS, STRAT))

IMGS = np.load(os.path.join(CACHE, "imgs.npy"), mmap_mode="r")
MASKS = np.load(os.path.join(CACHE, "masks.npy"), mmap_mode="r")

def train_aug():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.08, scale_limit=0.12, rotate_limit=10, border_mode=cv2.BORDER_REFLECT, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.Normalize(),
        ToTensorV2(transpose_mask=True)
    ])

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

class VScale(nn.Module):
    def __init__(self, m, k=2):
        super().__init__(); self.m, self.k = m, k
    def forward(self, x):
        x = F.interpolate(x, scale_factor=(self.k, 1), mode="bilinear", align_corners=False)
        seg, cls = self.m(x)
        return F.avg_pool2d(seg, (self.k, 1)), cls

def build_model(arch, encoder, pretrained=False):
    m = smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None, classes=4, aux_params=dict(classes=4, dropout=0.2))
    return VScale(m, 2) if "HR" in arch else m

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
    def __init__(self, in_channels=3, classes=4):
        super().__init__()
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(128, 64)
        
        self.seg_head = nn.Conv2d(64, classes, kernel_size=1)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(512, classes)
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

@torch.no_grad()
def predict(model, x, tta=False):
    seg, cls = model(x); seg, cls, n = seg.sigmoid(), cls.sigmoid(), 1
    if tta:
        for dims in ([-1], [-2], [-1, -2]):
            s_, c_ = model(x.flip(dims))
            seg, cls, n = seg + s_.flip(dims).sigmoid(), cls + c_.sigmoid(), n + 1
    return seg / n, cls / n

@torch.no_grad()
def val_stats_single(model, vloader, tta=False):
    model.eval()
    D, Ar, C, P, MX = [], [], [], [], []
    for x, y in vloader:
        x, y = x.to(DEV), y.to(DEV)
        with torch.amp.autocast("cuda", enabled=DEV == "cuda"):
            seg, cls = predict(model, x, tta)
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

def summarize_tune(tot, out):
    dices = [b[2] for b in out]
    specs = [b[3] for b in out]
    scores = [b[0] for b in out]
    mean_dice = float(np.mean(dices))
    mean_spec = float(np.mean(specs))
    combined = 0.7 * mean_dice + 0.3 * mean_spec
    return {
        "combined_score": round(combined, 4),
        "mean_fg_dice": round(mean_dice, 4),
        "mean_specificity": round(mean_spec, 4),
        "per_class": {
            DEFECTS[i]: {
                "score": round(scores[i], 4),
                "dice": round(dices[i], 4),
                "spec": round(specs[i], 4),
                "params": out[i][1]
            } for i in range(4)
        }
    }

if __name__ == "__main__":
    results = {}
    
    # 1. Evaluate ck_UnetSC-resnet18-f0-scratch.pth
    p_sc = os.path.join(OUT, "ck_UnetSC-resnet18-f0-scratch.pth")
    print("Evaluating ck_UnetSC-resnet18-f0-scratch.pth on Fold 0...")
    c_sc = torch.load(p_sc, map_location=DEV, weights_only=False)
    m_sc = build_model(c_sc["arch"], c_sc["encoder"], pretrained=False).to(DEV)
    m_sc.load_state_dict(c_sc["sd"])
    vl0 = torch.utils.data.DataLoader(CachedDS(SPLITS[0][1], val_aug()), batch_size=16, shuffle=False)
    st_sc = val_stats_single(m_sc, vl0, tta=False)
    tot_sc_fast, out_sc_fast = tune2(*st_sc, decouple=False, use_mx=False)
    tot_sc_full, out_sc_full = tune2(*st_sc, decouple=True, use_mx=True)
    results["UnetSC_resnet18_f0_scratch_fast"] = summarize_tune(tot_sc_fast, out_sc_fast)
    results["UnetSC_resnet18_f0_scratch_full"] = summarize_tune(tot_sc_full, out_sc_full)
    print("UnetSC-resnet18-f0-scratch (fast):", results["UnetSC_resnet18_f0_scratch_fast"]["combined_score"],
          "Dice:", results["UnetSC_resnet18_f0_scratch_fast"]["mean_fg_dice"],
          "Spec:", results["UnetSC_resnet18_f0_scratch_fast"]["mean_specificity"])
    del m_sc; torch.cuda.empty_cache()

    # 2. Evaluate ck_UnetHR-resnet34-f0..f4.pth (Fold 0 and 5-Fold OOF)
    print("Evaluating ck_UnetHR-resnet34-f0..f4.pth across all 5 folds...")
    D_l, Ar_l, C_l, P_l, MX_l = [], [], [], [], []
    r34_folds = {}
    for f in range(5):
        p_r34 = os.path.join(OUT, f"ck_UnetHR-resnet34-f{f}.pth")
        c_r34 = torch.load(p_r34, map_location=DEV, weights_only=False)
        m_r34 = build_model(c_r34["arch"], c_r34["encoder"], pretrained=False).to(DEV)
        m_r34.load_state_dict(c_r34["sd"])
        vl_f = torch.utils.data.DataLoader(CachedDS(SPLITS[f][1], val_aug()), batch_size=16, shuffle=False)
        st_f = val_stats_single(m_r34, vl_f, tta=False)
        tot_f, out_f = tune2(*st_f, decouple=False, use_mx=False)
        r34_folds[f"fold_{f}"] = summarize_tune(tot_f, out_f)
        print(f"  ResNet34 Fold {f}: score={r34_folds[f'fold_{f}']['combined_score']} "
              f"(Dice={r34_folds[f'fold_{f}']['mean_fg_dice']}, Spec={r34_folds[f'fold_{f}']['mean_specificity']})")
        D_l.append(st_f[0]); Ar_l.append(st_f[1]); C_l.append(st_f[2]); P_l.append(st_f[3]); MX_l.append(st_f[4])
        del m_r34; torch.cuda.empty_cache()

    results["UnetHR_resnet34_folds"] = r34_folds
    cat = lambda L: np.concatenate(L, 0)
    tot_r34_oof_fast, out_r34_oof_fast = tune2(cat(D_l), cat(Ar_l), cat(C_l), cat(P_l), cat(MX_l), decouple=False, use_mx=False)
    tot_r34_oof_full, out_r34_oof_full = tune2(cat(D_l), cat(Ar_l), cat(C_l), cat(P_l), cat(MX_l), decouple=True, use_mx=True)
    results["UnetHR_resnet34_5fold_oof_fast"] = summarize_tune(tot_r34_oof_fast, out_r34_oof_fast)
    results["UnetHR_resnet34_5fold_oof_full"] = summarize_tune(tot_r34_oof_full, out_r34_oof_full)
    print("ResNet34 5-Fold OOF (fast):", results["UnetHR_resnet34_5fold_oof_fast"]["combined_score"],
          "Dice:", results["UnetHR_resnet34_5fold_oof_fast"]["mean_fg_dice"],
          "Spec:", results["UnetHR_resnet34_5fold_oof_fast"]["mean_specificity"])
    print("ResNet34 5-Fold OOF (full):", results["UnetHR_resnet34_5fold_oof_full"]["combined_score"],
          "Dice:", results["UnetHR_resnet34_5fold_oof_full"]["mean_fg_dice"],
          "Spec:", results["UnetHR_resnet34_5fold_oof_full"]["mean_specificity"])

    with open("verified_model_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved verified_model_metrics.json")
