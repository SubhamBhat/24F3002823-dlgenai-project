import json
import numpy as np
import pandas as pd

df = pd.read_csv("industrial-surface-defect-detection/public/train.csv")
df["mask_rle"] = df["mask_rle"].fillna("")
def get_rle_area(rle):
    if not isinstance(rle, str) or not rle.strip():
        return 0
    s = rle.split()
    return sum(int(x) for x in s[1::2])

df["area_px"] = df["mask_rle"].apply(get_rle_area)
df["pos"] = df["area_px"] > 0

n_imgs = df["image_id"].nunique()
print(f"Total rows: {len(df)}, Unique images: {n_imgs}")

img_pos = df.groupby("image_id")["pos"].sum()
clean_cnt = int((img_pos == 0).sum())
multi_cnt = int((img_pos > 1).sum())
print(f"Clean images: {clean_cnt} ({clean_cnt/n_imgs*100:.2f}%)")
print(f"Defective images: {n_imgs - clean_cnt} ({(n_imgs - clean_cnt)/n_imgs*100:.2f}%), Multi-defect: {multi_cnt} ({multi_cnt/n_imgs*100:.2f}%)")

hw = 128 * 800
stats = {}
for d in ["defect_a", "defect_b", "defect_c", "defect_d"]:
    sub = df[(df["defect_type"] == d) & (df["pos"])]
    cnt = len(sub)
    prev = round(cnt / n_imgs * 100, 2)
    mean_px = int(round(sub["area_px"].mean()))
    median_px = int(round(sub["area_px"].median()))
    min_pct = round(sub["area_px"].min() / hw * 100, 2)
    max_pct = round(sub["area_px"].max() / hw * 100, 2)
    stats[d] = {
        "positive_images": cnt,
        "prevalence_pct": prev,
        "mean_area_px": mean_px,
        "median_area_px": median_px,
        "area_frac_range": f"{min_pct:.2f}% - {max_pct:.2f}%"
    }
    print(f"  {d}: cnt={cnt} ({prev:.2f}%), mean_px={mean_px}, median_px={median_px}, range={min_pct:.2f}% - {max_pct:.2f}%")

with open("verified_eda_stats.json", "w") as f:
    json.dump({"total_images": n_imgs, "clean_images": clean_cnt, "clean_pct": round(clean_cnt/n_imgs*100, 2), "multi_defect_images": multi_cnt, "classes": stats}, f, indent=2)
