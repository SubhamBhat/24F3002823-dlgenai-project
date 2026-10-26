import os, shutil, pandas as pd

# Source path from your dataset
src = "/kaggle/input/datasets/sb200512/paths5/submission_074.csv"
if not os.path.exists(src):
    # Fallback search if path varies slightly
    import glob
    cands = glob.glob("/kaggle/input/**/submission_074.csv", recursive=True)
    src = cands[0] if cands else None

assert src is not None and os.path.exists(src), f"File not found! Candidates checked: {cands if 'cands' in locals() else 'None'}"

dst = "/kaggle/working/submission.csv"

# Copy file
shutil.copyfile(src, dst)
print(f"✅ Successfully copied: {src} -> {dst}")
print(f"📦 File size: {os.path.getsize(dst) / (1024 * 1024):.2f} MB")

# Verification checks
df = pd.read_csv(dst)
print(f"📊 Total Rows: {len(df)} (expected: 12000)")
print(f"🔍 Columns: {df.columns.tolist()} (expected: ['ID', 'image_id', 'defect_type', 'mask_rle'])")
print(f"🛡️ Null count: {df.isna().sum().sum()} (must be 0)")
assert df.isna().sum().sum() == 0, "Error: Found null values!"

print("\n📈 Defect positive predictions:")
for d in ["defect_a", "defect_b", "defect_c", "defect_d"]:
    cnt = (df[df.defect_type == d]["mask_rle"].fillna("").str.strip() != "").sum()
    print(f"  {d}: {cnt} ({cnt / 3000 * 100:.1f}%)")

print("\n🚀 READY TO SUBMIT!")
