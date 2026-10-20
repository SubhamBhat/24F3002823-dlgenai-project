#!/usr/bin/env bash
set -e

echo "=== Setting up VM Environment for SurfaceGuard 0.74+ Training ==="

sudo apt update -y
sudo apt install -y python3.12-venv python3-pip unzip tmux git libgl1 libglib2.0-0

rm -rf ~/venv
python3 -m venv ~/venv
source ~/venv/bin/activate

pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install segmentation-models-pytorch albumentations scikit-learn timm opencv-python pandas wandb

python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0))"
echo "=== Environment Ready! ==="
