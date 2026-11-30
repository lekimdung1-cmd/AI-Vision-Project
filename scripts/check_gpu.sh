#!/bin/bash
# scripts/check_gpu.sh
# Kiểm tra thông tin GPU và môi trường trên Ubuntu
# 
# Sử dụng: bash scripts/check_gpu.sh
# Chỉ chạy lệnh kiểm tra, KHÔNG thay đổi hệ thống

echo "================================================"
echo "  AI Vision System – GPU & Environment Check"
echo "================================================"
echo ""

# OS Info
echo "── HỆ ĐIỀU HÀNH ──────────────────────────────"
cat /etc/os-release | grep -E "PRETTY_NAME|VERSION_ID"
echo ""

# Python
echo "── PYTHON ────────────────────────────────────"
python3 --version 2>/dev/null || echo "Python3 not found"
which python3 2>/dev/null || echo "python3 not in PATH"
echo ""

# GPU
echo "── GPU (nvidia-smi) ──────────────────────────"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
else
    echo "nvidia-smi not found. NVIDIA driver may not be installed."
fi
echo ""

# CUDA Toolkit
echo "── CUDA TOOLKIT ──────────────────────────────"
if command -v nvcc &> /dev/null; then
    nvcc --version
else
    echo "nvcc not found. CUDA Toolkit may not be installed."
    echo "Note: CUDA version in nvidia-smi != CUDA Toolkit installed"
fi
echo ""

# CPU & RAM
echo "── CPU & RAM ─────────────────────────────────"
echo "CPU:"
lscpu | grep -E "Model name|CPU\(s\):|Thread|Core"
echo ""
echo "RAM:"
free -h
echo ""

# Disk
echo "── DISK ──────────────────────────────────────"
df -h | grep -E "Filesystem|/dev/"
echo ""

# PyTorch (nếu đã cài trong venv)
echo "── PYTORCH CHECK ─────────────────────────────"
if python3 -c "import torch" 2>/dev/null; then
    python3 -c "
import torch
print('PyTorch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA version:', torch.version.cuda)
    print('GPU count:', torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f'GPU {i}: {props.name}')
        print(f'  VRAM: {props.total_memory / 1024**3:.1f} GB')
else:
    print('Warning: CUDA not available to PyTorch')
    print('  Check: pip show torch (must be CUDA-enabled build)')
"
else
    echo "PyTorch not found in current Python environment"
    echo "Install: pip install torch --index-url https://download.pytorch.org/whl/cu121"
fi
echo ""

echo "================================================"
echo "  Check complete."
echo "================================================"
