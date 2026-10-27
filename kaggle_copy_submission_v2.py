# ==============================================================================
# SurfaceGuard AI: Direct CSV Input -> Output Submitter (Instant Submission)
# Takes the pre-computed champion submission CSV from /kaggle/input
# and writes strictly verified /kaggle/working/submission.csv in < 2 seconds.
# ==============================================================================
import os, glob, shutil
import pandas as pd

print("="*70)
print("LOCATING 5-FOLD 30-EPOCH CHAMPION SUBMISSION CSV IN /kaggle/input")
print("="*70)

cands = (
    glob.glob("/kaggle/input/**/submission_convnext_5folds_30ep.csv", recursive=True)
    or glob.glob("/kaggle/input/**/submission*.csv", recursive=True)
)

# Exclude sample_submission.csv
cands = [c for c in cands if "sample_submission" not in os.path.basename(c)]

if not cands:
    raise FileNotFoundError("Could not find any submission CSV in /kaggle/input! Please attach your dataset containing submission_convnext_5folds_30ep.csv.")

input_csv = cands[0]
print(f"Found Champion CSV: {input_csv} ({os.path.getsize(input_csv)/1024/1024:.2f} MB)")

# Copy directly to working directory
out_path = "/kaggle/working/submission.csv"
shutil.copyfile(input_csv, out_path)

# Strict verification
df = pd.read_csv(out_path)
print("\n" + "="*70)
print("STRICT SUBMISSION VERIFICATION")
print("="*70)
print(f"Destination: {out_path} ({os.path.getsize(out_path)/1024/1024:.2f} MB)")
print(f"Total Rows : {len(df)} (Required: 12000)")
print(f"Null Values: {df.isna().sum().sum()} (Required: 0)")
print(f"Columns    : {list(df.columns)}")

assert len(df) == 12000, f"Error: Row count is {len(df)}, expected 12000!"
assert df.isna().sum().sum() == 0, "Error: Submission contains null values!"
assert list(df.columns) == ["ID", "image_id", "defect_type", "mask_rle"], "Error: Column names mismatch!"

for d in ["defect_a", "defect_b", "defect_c", "defect_d"]:
    cnt = (df[df.defect_type == d]["mask_rle"].str.strip() != "").sum()
    print(f"  {d}: {cnt} positive images ({cnt/3000*100:.1f}%)")

print("\n" + "="*70)
print("✅ SUCCESS: /kaggle/working/submission.csv is 100% verified and ready for scoring!")
print("="*70)
