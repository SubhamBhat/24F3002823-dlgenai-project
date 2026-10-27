import os, sys, time, paramiko

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

HOST = "185.165.50.62"
PORT = 22
USER = "riftuser"
PASS = "vhD952Mw7khaAEqq"
REMOTE_DIR = "/home/riftuser/dlgenai/checkpoints_30ep"
LOCAL_DIR = os.path.join(os.path.dirname(__file__), "checkpoints_30ep")

os.makedirs(LOCAL_DIR, exist_ok=True)

def download_checkpoints():
    print(f"Connecting to {HOST}...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    sftp = ssh.open_sftp()
    
    files = sftp.listdir(REMOTE_DIR)
    for f in sorted(files):
        remote_f = f"{REMOTE_DIR}/{f}"
        local_f = os.path.join(LOCAL_DIR, f)
        stat = sftp.stat(remote_f)
        size_mb = stat.st_size / 1024 / 1024
        print(f"Downloading {f} ({size_mb:.1f} MB)...", flush=True)
        t0 = time.time()
        sftp.get(remote_f, local_f)
        elapsed = time.time() - t0
        speed = size_mb / elapsed if elapsed > 0 else 0
        print(f"  [OK] Downloaded in {elapsed:.1f}s ({speed:.1f} MB/s)", flush=True)
        
    sftp.close()
    ssh.close()
    print(f"\nAll files successfully downloaded to {LOCAL_DIR}!")

if __name__ == "__main__":
    download_checkpoints()
