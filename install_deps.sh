#!/usr/bin/env bash
set -e

echo "=== Installing system packages ==="
sudo apt update -y
sudo apt install -y python3-pip python3.12-venv tmux git unzip libgl1 libglib2.0-0

echo "=== Creating virtual environment ==="
rm -rf "$HOME/venv"
python3 -m venv "$HOME/venv"
source "$HOME/venv/bin/activate"

echo "=== Upgrading pip ==="
pip install --upgrade pip

echo "=== Installing PyTorch with CUDA 12.4 ==="
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

echo "=== Installing ML dependencies ==="
pip install segmentation-models-pytorch albumentations timm opencv-python pandas scikit-learn wandb kaggle

echo "=== Verifying CUDA and libraries ==="
python -c "import torch, smp, timm, albumentations, wandb; print('CUDA Available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo "=== Downloading dataset via Kaggle API ==="
mkdir -p "$HOME/dlgenai/data"
cd "$HOME/dlgenai/data"
if [ ! -f "train.csv" ]; then
    kaggle competitions download -c industrial-surface-defect-detection
    unzip -q -o industrial-surface-defect-detection.zip
    echo "Dataset unzipped successfully!"
else
    echo "train.csv already exists!"
fi

echo "=== Setup Completely Finished! ==="
