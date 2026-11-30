# docs/UBUNTU_DEPLOYMENT.md
# Hướng dẫn Triển khai trên Ubuntu GPU Server

> **TRẠNG THÁI**: Đã hoàn tất kiểm tra và huấn luyện trên Ubuntu VM (`Ubuntu 26.04.1 LTS`, `i7-14700 4 vCPU`, `15 GiB RAM`, CPU-only).
> Tài liệu này giữ làm hướng dẫn triển khai cho các máy Ubuntu Server tiếp theo (có hoặc không có GPU).

---

## ⚠️ TRƯỚC KHI BẮT ĐẦU

Không thực hiện bất kỳ bước nào dưới đây khi chưa nhận được:
- IP địa chỉ của VM
- SSH credentials (username và password hoặc private key)
- Thông tin GPU và cấu hình VM

---

## 1. CHECKLIST KIỂM TRA VM (Thực hiện ngay sau khi nhận VM)

```bash
# 1. SSH vào VM
ssh username@<IP_ADDRESS>

# 2. Kiểm tra OS
cat /etc/os-release

# 3. Kiểm tra GPU và VRAM
nvidia-smi

# 4. Kiểm tra NVIDIA Driver version
nvidia-smi | grep "Driver Version"

# 5. Kiểm tra CPU
lscpu | grep -E "Model name|CPU\(s\)|Thread"

# 6. Kiểm tra RAM
free -h

# 7. Kiểm tra Disk
df -h

# 8. Kiểm tra Python
python3 --version
which python3

# 9. Kiểm tra pip
pip3 --version

# 10. Kiểm tra CUDA Toolkit (khác với CUDA version trong nvidia-smi!)
nvcc --version 2>/dev/null || echo "CUDA Toolkit chưa cài hoặc chưa trong PATH"
```

**Điền thông tin sau khi kiểm tra:**

| Thông số | Giá trị (điền vào) |
|----------|-------------------|
| OS | — |
| GPU Model | — |
| VRAM | — |
| NVIDIA Driver | — |
| CUDA Version (nvidia-smi) | — |
| CUDA Toolkit | — |
| RAM | — |
| Disk | — |
| Python version | — |

---

## 2. SETUP MÔI TRƯỜNG PYTHON

```bash
# Bước 1: Cập nhật package manager
sudo apt update

# Bước 2: Cài đặt Python dependencies (nếu cần)
sudo apt install -y python3-pip python3-venv python3-dev build-essential

# Bước 3: Tạo virtual environment
cd ~/ai-vision-project
python3 -m venv venv
source venv/bin/activate

# Bước 4: Cập nhật pip
pip install --upgrade pip

# Bước 5: Cài PyTorch với CUDA phù hợp
# Tìm lệnh cài đúng tại: https://pytorch.org/get-started/locally/
# Ví dụ cho CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Bước 6: Kiểm tra CUDA
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

# Bước 7: Cài các dependencies còn lại
pip install -r requirements.txt
```

---

## 3. TRANSFER SOURCE CODE

```bash
# Option A: Git clone (nếu repository đã có trên git server)
git clone <repository-url> ~/ai-vision-project

# Option B: rsync từ Windows
# Chạy từ Windows (Git Bash hoặc WSL):
rsync -avz --exclude='.git' --exclude='venv' --exclude='datasets/' \
  /e/Fall_Down/ username@<IP>:~/ai-vision-project/

# Option C: scp
# Nén project trước (trừ datasets lớn):
# zip -r project.zip . -x "venv/*" "datasets/*" ".git/*"
# scp project.zip username@<IP>:~/
# ssh username@<IP> "unzip ~/project.zip -d ~/ai-vision-project"
```

---

## 4. TRANSFER DATASETS

> ⚠️ **Chỉ transfer datasets đã được xác nhận license và được phép sử dụng.**

```bash
# Transfer từ Windows sang Ubuntu VM
# Chạy từ Windows (Git Bash hoặc WSL):

# Hand Gesture Dataset (nhỏ, tự thu thập)
rsync -avz /e/Fall_Down/datasets/hand_gesture/processed/ \
  username@<IP>:~/ai-vision-project/datasets/hand_gesture/processed/

# Fall Detection Dataset (lớn - cân nhắc bandwidth)
rsync -avz --progress /e/Fall_Down/datasets/fall_detection/processed/ \
  username@<IP>:~/ai-vision-project/datasets/fall_detection/processed/
```

---

## 5. TRAINING SCRIPTS

```bash
# Script kiểm tra GPU
bash scripts/check_gpu.sh

# Train Gesture model
python scripts/train_gesture.py \
  --config configs/gesture_config.yaml \
  --data datasets/hand_gesture/processed \
  --output models/hand_gesture

# Train Fall Detection (baseline)
python scripts/train_fall.py \
  --config configs/fall_config.yaml \
  --data datasets/fall_detection/processed \
  --output models/fall_detection

# Train trong background (nohup)
nohup python scripts/train_fall.py \
  --config configs/fall_config.yaml \
  > logs/training_fall.log 2>&1 &

# Xem log
tail -f logs/training_fall.log
```

---

## 6. DOWNLOAD RESULTS VỀ LOCAL

```bash
# Download model checkpoints
rsync -avz username@<IP>:~/ai-vision-project/models/ /e/Fall_Down/models/

# Download reports
rsync -avz username@<IP>:~/ai-vision-project/reports/ /e/Fall_Down/reports/

# Download logs
rsync -avz username@<IP>:~/ai-vision-project/logs/ /e/Fall_Down/logs/
```

---

## 7. NOTES VỀ WEBCAM

> ⚠️ **Webcam trên máy local KHÔNG tự động xuất hiện trong VM từ xa.**
>
> Trên Ubuntu VM:
> - Dùng video file thay vì webcam cho training và evaluation
> - Nếu muốn test real-time → chạy inference trên máy Windows local
> - RTSP streaming chỉ thiết lập khi có network setup phù hợp

---

*Cập nhật: 2026-11-30 | Trạng thái: Chờ VM*
