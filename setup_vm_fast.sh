#!/usr/bin/env bash
set -e

echo "======================================================================"
echo "SurfaceGuard AI: Fast VM Setup for Full 5-Fold 30-Epoch ConvNeXt Training"
echo "======================================================================"

# 1. System packages
sudo apt update -y
sudo apt install -y python3-pip python3-venv tmux git curl unzip libgl1 libglib2.0-0 htop nvtop

# 2. Virtual Environment
if [ ! -d "$HOME/venv" ]; then
    python3 -m venv "$HOME/venv"
fi
source "$HOME/venv/bin/activate"

# 3. Python libraries
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install segmentation-models-pytorch albumentations timm opencv-python pandas scikit-learn wandb

# 4. Verify GPU
python3 -c "import torch; print('CUDA Available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo "======================================================================"
echo "VM Setup Complete! Virtual environment is active in ~/venv"
echo "To run training in background with tmux:"
echo "  tmux new -s train30"
echo "  source ~/venv/bin/activate"
echo "  python train_vm_convnext_30ep_5folds.py"
echo "======================================================================"
