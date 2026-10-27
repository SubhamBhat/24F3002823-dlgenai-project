import os, sys, time, paramiko

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

HOST = "185.165.50.62"
PORT = 22
USER = "riftuser"
PASS = "vhD952Mw7khaAEqq"
REMOTE_SUB = "/home/riftuser/dlgenai/checkpoints_30ep/submission_convnext_5folds_30ep.csv"
LOCAL_SUB = os.path.join(os.path.dirname(__file__), "submission_convnext_5folds_30ep.csv")

def download_submission():
    print(f"Connecting to {HOST}...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    sftp = ssh.open_sftp()
    
    try:
        attrs = sftp.stat(REMOTE_SUB)
        size_mb = attrs.st_size / 1024 / 1024
        print(f"Found remote submission file ({size_mb:.2f} MB). Downloading...")
        sftp.get(REMOTE_SUB, LOCAL_SUB)
        print(f"✅ Successfully downloaded submission to: {LOCAL_SUB}")
    except FileNotFoundError:
        print(f"⚠️ Submission file not found at {REMOTE_SUB}. Training is likely still in progress.")
    finally:
        sftp.close()
        ssh.close()

if __name__ == "__main__":
    download_submission()
