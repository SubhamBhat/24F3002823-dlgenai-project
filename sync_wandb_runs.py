import os, glob, subprocess, sys

BASE_URL = "https://api.wandb.ai"
API_KEY = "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"
PROJECT = "24f3002823-t32026"
ENTITY = "24f3002823-indian-institute-of-technology-madras"

env = os.environ.copy()
env["WANDB_API_KEY"] = API_KEY
env["WANDB_BASE_URL"] = BASE_URL

run_dirs = sorted(glob.glob("wandb/offline-run-*"))
print(f"Total offline runs found: {len(run_dirs)}")

success, skipped, failed = 0, 0, 0
for rdir in run_dirs:
    # Filter out empty or crashed 0.01MB run stubs
    total_size = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(rdir) for f in fn)
    if total_size < 50 * 1024:
        print(f"Skipping empty stub run: {os.path.basename(rdir)} ({total_size/1024:.1f} KB)")
        skipped += 1
        continue
    
    cmd = [
        sys.executable, "-m", "wandb", "sync",
        "--project", PROJECT,
        "--entity", ENTITY,
        rdir
    ]
    print(f"\n---> Syncing: {os.path.basename(rdir)} ({total_size/1024:.1f} KB)...")
    res = subprocess.run(cmd, env=env)
    if res.returncode == 0:
        success += 1
        print(f"[OK] Successfully synced {os.path.basename(rdir)}")
    else:
        failed += 1
        print(f"[FAIL] Failed syncing {os.path.basename(rdir)} (code: {res.returncode})")

print(f"\n==========================================")
print(f"SYNC COMPLETED: {success} synced, {skipped} skipped stubs, {failed} failed.")
print(f"==========================================")
