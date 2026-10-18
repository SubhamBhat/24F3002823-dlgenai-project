"""
Fold-0 diagnostic (inference only, ~5-8 min). Uses resnet34-f0 + resnext50-f0 with flip TTA.
Reports per defect:
  - detection rate / FP rate under the tuned gates
  - Dice on detected positives vs overall Dice on positives (misses count as 0)
  - Dice by GT-size quartile (small vs large defects)
  - mask bloat (pred area / GT area) on detected positives
  - oracle upper bounds: best single threshold per image, and "perfect detection" Dice
Run:  python diagnose_fold0.py   then paste the output.
"""
import os, warnings, numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")

ROOT = os.path.abspath("industrial-surface-defect-detection/public")
OUT = os.path.abspath("checkpoints_local"); CACHE = os.path.abspath("cache_local")
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BS = 8
# tuned params from evaluation_final.log: (te, td, min_frac, cls_thr, max_p)
PRM = {0: (0.40, 0.50, 3e-4, 0.15, 0.0), 1: (0.40, 0.60, 1e-3, 0.0, 0.65),
       2: (0.50, 0.60, 2e-3, 0.25, 0.85), 3: (0.35, 0.70, 1e-3, 0.0, 0.0)}
OR_THRS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

df = pd.read_csv(f"{ROOT}/train.csv"); df["mask_rle"] = df["mask_rle"].fillna("")
rles = {}
for iid, g in df.groupby("image_id"):
    d = dict(zip(g.defect_type, g.mask_rle)); rles[iid] = [d.get(k, "") for k in DEFECTS]
IDS = np.array(sorted(rles))
LAB = np.array([[int(bool(r.strip())) for r in rles[i]] for i in IDS])
SPLITS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(IDS, ["".join(map(str, l)) for l in LAB]))
IMGS = np.load(f"{CACHE}/imgs.npy", mmap_mode="r"); MASKS = np.load(f"{CACHE}/masks.npy", mmap_mode="r")

class VScale(nn.Module):
    def __init__(self, m, k=2): super().__init__(); self.m, self.k = m, k
    def forward(self, x):
        x = F.interpolate(x, scale_factor=(self.k, 1), mode="bilinear", align_corners=False)
        s, c = self.m(x); return F.avg_pool2d(s, (self.k, 1)), c

def load_one(p):
    c = torch.load(p, map_location=DEV, weights_only=False)
    m = smp.Unet(c["encoder"], encoder_weights=None, classes=4, aux_params=dict(classes=4, dropout=0.2))
    m = VScale(m, 2) if "HR" in c["arch"] else m
    m.load_state_dict(c["sd"]); return m.to(DEV).eval()

@torch.no_grad()
def predict(m, x):
    s, c = m(x); s, c, n = s.sigmoid(), c.sigmoid(), 1
    for d in ([-1], [-2], [-1, -2]):
        s_, c_ = m(x.flip(d)); s, c, n = s + s_.flip(d).sigmoid(), c + c_.sigmoid(), n + 1
    return s / n, c / n

class DS(torch.utils.data.Dataset):
    def __init__(self, ix): self.ix = ix; self.a = A.Compose([A.Normalize(), ToTensorV2(transpose_mask=True)])
    def __len__(self): return len(self.ix)
    def __getitem__(self, i):
        j = self.ix[i]; o = self.a(image=np.array(IMGS[j]), mask=np.array(MASKS[j])); return o["image"], o["mask"].float()

models = [load_one(f"{OUT}/ck_UnetHR-resnet34-f0.pth"), load_one(f"{OUT}/ck_UnetHR-resnext50_32x4d-f0.pth")]
dl = torch.utils.data.DataLoader(DS(SPLITS[0][1]), batch_size=BS, num_workers=0)

rows = []  # per image per defect
for bi, (x, y) in enumerate(dl):
    x, y = x.to(DEV), y.to(DEV)
    with torch.amp.autocast("cuda", enabled=DEV == "cuda"):
        outs = [predict(m, x) for m in models]
    seg = torch.stack([o[0].float() for o in outs]).mean(0); cls = torch.stack([o[1].float() for o in outs]).mean(0)
    hw = y.shape[2] * y.shape[3]; ys = y.sum((2, 3))
    def dice(p): return 2 * (p * y).sum((2, 3)) / (p.sum((2, 3)) + ys + 1e-7)
    orc = torch.stack([dice((seg > t).float()) for t in OR_THRS], -1).max(-1).values
    for b in range(x.shape[0]):
        for c in range(4):
            te, td, mf, cg, tm = PRM[c]
            pe = (seg[b, c] > te).float(); pd_ = (seg[b, c] > td).float()
            keep = bool(pd_.mean() >= mf and pe.sum() > 0 and cls[b, c] >= cg and seg[b, c].max() >= tm)
            inter = (pe * y[b, c]).sum().item(); psum = pe.sum().item(); gsum = ys[b, c].item()
            rows.append(dict(c=c, gt=gsum / hw, pos=gsum > 0, keep=keep, psum=psum / hw,
                             dice=(2 * inter / (psum + gsum + 1e-7)) if keep else 0.0, oracle=orc[b, c].item()))
    if bi % 50 == 0: print(f"batch {bi}/{len(dl)}", flush=True)

R = pd.DataFrame(rows).rename(columns={"gt": "gta"})
R.to_csv("diagnose_fold0_rows.csv", index=False)
print("\n" + "=" * 90)
for c in range(4):
    r = R[R.c == c]; P, N = r[r.pos], r[~r.pos]
    det = P[P.keep]
    fg = P.dice.mean(); spec = 1 - N.keep.mean()
    print(f"\n{DEFECTS[c]}  (positives={len(P)}, negatives={len(N)})")
    print(f"  Score proxy 0.7*FgDice+0.3*Spec : {0.7*fg+0.3*spec:.4f}   FgDice={fg:.3f}  Spec={spec:.3f}")
    print(f"  Detection rate on positives     : {P.keep.mean():.3f}   FP rate on negatives: {N.keep.mean():.3f}")
    print(f"  Dice when detected              : {det.dice.mean():.3f}   (misses cost {fg - 0:.3f} -> ceiling if all detected at this quality: {0.7*det.dice.mean()+0.3*spec:.4f})")
    print(f"  Oracle best-threshold Dice (all positives, no gating): {P.oracle.mean():.3f}")
    print(f"  Bloat (pred area / GT area, detected): median {np.median(det.psum/np.maximum(det.gta,1e-9)):.2f}")
    q = pd.qcut(P.gta, 4, duplicates="drop")
    g = P.groupby(q, observed=True).agg(gt_area=("gta", "median"), detect=("keep", "mean"), dice_all=("dice", "mean"), oracle=("oracle", "mean"))
    print("  By GT-size quartile (small -> large):"); print(g.round(3).to_string())
print("=" * 90)
R.to_csv("diagnose_fold0_rows.csv", index=False)
print("Saved diagnose_fold0_rows.csv")
