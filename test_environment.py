"""
Environment & GPU verification script for SurfaceGuard Local
"""
import torch, psutil, os

print("=" * 60)
print("SurfaceGuard Environment Check")
print("=" * 60)
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA device count: {torch.cuda.device_count()}")
    print(f"Device name: {torch.cuda.get_device_name(0)}")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"VRAM: {vram_gb:.2f} GB")
    # Quick dummy forward/backward test
    x = torch.randn(4, 3, 256, 800, device="cuda", dtype=torch.float16)
    conv = torch.nn.Conv2d(3, 4, 3, padding=1).cuda().half()
    y = conv(x)
    loss = y.sum()
    loss.backward()
    print("CUDA tensor test: SUCCESS (Allocated memory:", f"{torch.cuda.memory_allocated() / 1e6:.1f} MB)")
else:
    print("\nCUDA is currently FALSE in this Python environment.")
    print("To activate your RTX 3050 GPU, run this command in terminal:")
    print("pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")

print("=" * 60)
