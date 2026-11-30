#!/bin/bash
# scripts/setup_ubuntu.sh
# Script cài đặt môi trường trên Ubuntu GPU Server
#
# Sử dụng: bash scripts/setup_ubuntu.sh
# 
# LƯU Ý:
#   - Chạy script này TRONG thư mục project
#   - Kiểm tra GPU và CUDA trước khi chạy: bash scripts/check_gpu.sh
#   - Điều chỉnh CUDA_VERSION bên dưới cho phù hợp với máy

set -e  # Dừng nếu có lỗi

echo "================================================"
echo "  AI Vision System – Ubuntu Setup"
echo "================================================"
echo ""

# ── Cấu hình (điều chỉnh trước khi chạy) ────────────────────
PYTHON_VERSION="python3"       # Điều chỉnh: python3.10, python3.11, v.v.
VENV_DIR="venv"
CUDA_VERSION="cu121"           # cu118 | cu121 | cu124 (theo nvidia-smi)
PYTORCH_INDEX="https://download.pytorch.org/whl/${CUDA_VERSION}"

echo "Cấu hình:"
echo "  Python: $PYTHON_VERSION"
echo "  Virtual env: $VENV_DIR"
echo "  CUDA target: $CUDA_VERSION"
echo ""
echo "Nhấn Ctrl+C để hủy, Enter để tiếp tục..."
read

# ── Bước 1: Kiểm tra Python ──────────────────────────────────
echo "[1/6] Kiểm tra Python..."
$PYTHON_VERSION --version || { echo "ERROR: $PYTHON_VERSION không tìm thấy"; exit 1; }

# ── Bước 2: Tạo virtual environment ──────────────────────────
echo "[2/6] Tạo virtual environment '$VENV_DIR'..."
if [ -d "$VENV_DIR" ]; then
    echo "  '$VENV_DIR' đã tồn tại. Bỏ qua tạo mới."
else
    $PYTHON_VERSION -m venv $VENV_DIR
    echo "  Đã tạo virtual environment."
fi

# ── Bước 3: Activate venv ────────────────────────────────────
echo "[3/6] Activate virtual environment..."
source $VENV_DIR/bin/activate
echo "  Python in venv: $(which python)"
echo "  Python version: $(python --version)"

# ── Bước 4: Cập nhật pip ─────────────────────────────────────
echo "[4/6] Cập nhật pip..."
pip install --upgrade pip

# ── Bước 5: Cài PyTorch với CUDA ────────────────────────────
echo "[5/6] Cài PyTorch với CUDA support ($CUDA_VERSION)..."
echo "  Source: $PYTORCH_INDEX"
pip install torch torchvision --index-url $PYTORCH_INDEX

# Kiểm tra CUDA
python -c "
import torch
available = torch.cuda.is_available()
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {available}')
if available:
    print(f'GPU: {torch.cuda.get_device_name(0)}')
else:
    print('WARNING: CUDA not available. Check CUDA version compatibility.')
"

# ── Bước 6: Cài requirements ─────────────────────────────────
REQ_FILE="requirements-ubuntu.txt"
if [ ! -f "$REQ_FILE" ]; then
    REQ_FILE="requirements.txt"
fi
echo "[6/6] Cài $REQ_FILE..."
pip install -r "$REQ_FILE"

echo ""
echo "================================================"
echo "  Setup hoàn thành!"
echo ""
echo "  Để activate venv:"
echo "    source $VENV_DIR/bin/activate"
echo ""
echo "  Kiểm tra GPU:"
echo "    bash scripts/check_gpu.sh"
echo "================================================"
