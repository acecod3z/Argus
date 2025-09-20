# gpu_check.py - Run this to diagnose GPU issues
import torch
import sys

print("=== GPU DIAGNOSTICS ===")
print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available in PyTorch: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    print(f"Current device: {torch.cuda.current_device()}")
else:
    print("❌ CUDA not available - possible reasons:")
    print("1. PyTorch CPU-only version installed")
    print("2. CUDA drivers not installed")
    print("3. CUDA version mismatch")

# Check NVIDIA driver
try:
    import subprocess
    result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
    if result.returncode == 0:
        print("\n=== NVIDIA-SMI OUTPUT ===")
        print(result.stdout)
    else:
        print("❌ nvidia-smi not found - NVIDIA drivers may not be installed")
except Exception as e:
    print(f"❌ Error running nvidia-smi: {e}")

# Test GPU computation
if torch.cuda.is_available():
    try:
        x = torch.randn(3, 3).cuda()
        y = x + x
        print("✅ GPU computation test passed!")
    except Exception as e:
        print(f"❌ GPU computation test failed: {e}")