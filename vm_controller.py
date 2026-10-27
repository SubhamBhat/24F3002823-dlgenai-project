import sys, os, time, paramiko

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

HOST = "185.165.50.62"
PORT = 22
USER = "riftuser"
PASS = "vhD952Mw7khaAEqq"

def get_client():
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    return ssh

def run_cmd(cmd, print_output=True):
    print(f"\n[RUNNING ON VM]: {cmd}")
    ssh = get_client()
    stdin, stdout, stderr = ssh.exec_command(cmd, get_pty=True)
    out_lines = []
    while not stdout.channel.exit_status_ready() or stdout.channel.recv_ready():
        if stdout.channel.recv_ready():
            chunk = stdout.channel.recv(1024).decode('utf-8', errors='replace')
            if print_output:
                try:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                except Exception:
                    sys.stdout.buffer.write(chunk.encode('utf-8', errors='replace'))
                    sys.stdout.flush()
            out_lines.append(chunk)
        time.sleep(0.1)
    status = stdout.channel.recv_exit_status()
    ssh.close()
    return status, "".join(out_lines)

def upload_file(local_path, remote_path):
    print(f"Uploading {local_path} -> {remote_path}...")
    ssh = get_client()
    sftp = ssh.open_sftp()
    
    file_size = os.path.getsize(local_path)
    last_print = [time.time()]
    
    def callback(transferred, total):
        now = time.time()
        if now - last_print[0] >= 3.0 or transferred == total:
            last_print[0] = now
            pct = transferred / total * 100
            mb = transferred / 1024 / 1024
            total_mb = total / 1024 / 1024
            print(f"  Progress: {pct:.1f}% ({mb:.1f}/{total_mb:.1f} MB)")
            
    sftp.put(local_path, remote_path, callback=callback)
    sftp.close()
    ssh.close()
    print("Upload complete!")

def setup_sudo():
    print("Setting up passwordless sudo...")
    cmd = "echo 'vhD952Mw7khaAEqq' | sudo -S bash -c 'echo \"riftuser ALL=(ALL) NOPASSWD:ALL\" > /etc/sudoers.d/riftuser' && sudo whoami"
    return run_cmd(cmd)

def upload_fast(local_path, remote_path):
    print(f"Fast uploading {local_path} -> {remote_path}...")
    ssh = get_client()
    sftp = ssh.open_sftp()
    
    file_size = os.path.getsize(local_path)
    t0 = time.time()
    last_t = [t0]
    transferred = 0
    chunk_size = 4 * 1024 * 1024  # 4 MB chunk
    
    with open(local_path, "rb") as fl, sftp.open(remote_path, "wb") as fr:
        fr.set_pipelined(True)
        while True:
            chunk = fl.read(chunk_size)
            if not chunk:
                break
            fr.write(chunk)
            transferred += len(chunk)
            now = time.time()
            if now - last_t[0] >= 2.0 or transferred == file_size:
                last_t[0] = now
                speed_mb = (transferred / (now - t0)) / 1024 / 1024
                pct = transferred / file_size * 100
                print(f"  {pct:.1f}% ({transferred/1024/1024:.1f}/{file_size/1024/1024:.1f} MB) @ {speed_mb:.2f} MB/s", flush=True)

    sftp.close()
    ssh.close()
    print(f"Upload complete in {time.time()-t0:.1f}s!")

def download_data():
    cmd = 'mkdir -p ~/dlgenai/data && cd ~/dlgenai/data && ~/venv/bin/kaggle competitions download -c industrial-surface-defect-detection && unzip -q -o industrial-surface-defect-detection.zip && ls -lh'
    return run_cmd(cmd)

def verify_env():
    cmd = '~/venv/bin/python3 -c "import torch, segmentation_models_pytorch, timm; print(\'CUDA:\', torch.cuda.is_available(), \'|\', torch.cuda.get_device_name(0))"'
    return run_cmd(cmd)

def add_ssh_key():
    pub_key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAILqccQcTAYaNMHr9oQ9D1vlxVrShT9uGHeCA3M6MrjVs subhambhat2005@gmail.com"
    cmd = f'mkdir -p ~/.ssh && chmod 700 ~/.ssh && echo "{pub_key}" >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && echo "KEY_ADDED_OK"'
    return run_cmd(cmd)

def launch_training():
    print("Launching full 5-fold 30-epoch training in tmux session 'train30'...")
    kill_cmd = "tmux kill-session -t train30 2>/dev/null || true"
    run_cmd(kill_cmd, print_output=False)
    
    start_cmd = (
        "tmux new-session -d -s train30 "
        "'cd /home/riftuser/dlgenai && "
        "source /home/riftuser/venv/bin/activate && "
        "python train_vm_convnext_30ep_5folds.py 2>&1 | tee training_30ep.log'"
    )
    status, out = run_cmd(start_cmd)
    time.sleep(3)
    
    # Check if tmux is running
    check_status, check_out = run_cmd("tmux ls")
    print(f"Active tmux sessions:\n{check_out}")
    return status

def check_log(lines=30):
    cmd = f"tail -n {lines} /home/riftuser/dlgenai/training_30ep.log 2>/dev/null || echo 'Waiting for log file...'"
    return run_cmd(cmd)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--start":
        launch_training()
    elif len(sys.argv) > 1 and sys.argv[1] == "--log":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
        check_log(n)
    elif len(sys.argv) > 1 and sys.argv[1] == "--key":
        add_ssh_key()
    elif len(sys.argv) > 2 and sys.argv[1] == "--upload":
        upload_fast(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 1 and sys.argv[1] == "--data":
        download_data()
    elif len(sys.argv) > 1 and sys.argv[1] == "--verify":
        verify_env()
    elif len(sys.argv) > 1 and sys.argv[1] == "--sudo":
        setup_sudo()
    elif len(sys.argv) > 2 and sys.argv[1] == "--upload":
        upload_file(sys.argv[2], sys.argv[3])
    else:
        cmd = "nvidia-smi" if len(sys.argv) < 2 else " ".join(sys.argv[1:])
        status, out = run_cmd(cmd)
        sys.exit(status)
