# AI Vision System – Fall Detection & Hand Gesture Recognition

> **Dự án Computer Vision** phát hiện té ngã (Fall Detection) và nhận diện cử chỉ bàn tay (Hand Gesture Recognition) theo thời gian thực.

---

## 📋 Mục lục

- [Giới thiệu](#-giới-thiệu)
- [Kiến trúc hệ thống](#-kiến-trúc-hệ-thống)
- [Môi trường phát triển](#-môi-trường-phát-triển)
- [Cài đặt](#-cài-đặt)
- [Cấu trúc dự án](#-cấu-trúc-dự-án)
- [Lộ trình phát triển](#-lộ-trình-phát-triển)
- [Tài liệu](#-tài-liệu)
- [License](#-license)

---

## 🎯 Giới thiệu

**AI Vision System** là hệ thống Computer Vision tích hợp hai module độc lập:

### Module A – Fall Detection (Phát hiện té ngã)
- Phát hiện người qua camera hoặc video
- Trích xuất 17 body keypoints bằng YOLO Pose
- Phân tích chuỗi chuyển động qua nhiều frames
- Phân biệt té ngã với các hoạt động bình thường (ngồi, cúi, nằm nghỉ)
- Xác nhận sự kiện bằng State Machine có temporal confirmation

### Module B – Hand Gesture Recognition (Nhận diện cử chỉ bàn tay)
- Phát hiện 21 hand landmarks bằng MediaPipe
- Nhận diện 5 cử chỉ: OPEN_PALM, FIST, THUMBS_UP, POINTING, OK_SIGN
- Xử lý trường hợp không nhận diện được (UNKNOWN)
- Thực hiện theo thời gian thực với confidence score

### Module C – Alert System
- Ghi nhận và xuất sự kiện (JSON/CSV)
- Cooldown và xác nhận trạng thái
- Tránh cảnh báo lặp lại

---

## 🏗 Kiến trúc hệ thống

Xem chi tiết: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## 💻 Môi trường phát triển

| Thông số | Giá trị |
|----------|---------|
| OS | Windows (Local Dev) / Ubuntu (Training & Deploy) |
| GPU | NVIDIA GeForce RTX 3050 Laptop |
| VRAM | 4096 MiB |
| NVIDIA Driver | 566.07 |
| CUDA Version (Driver) | 12.7 |
| Python | 3.12.10 |
| PyTorch | Cài bản CUDA (`cu121`/`cu124`) trong `venv` |
| Ultralytics | `>=8.1.0` |
| MediaPipe | `>=0.10.14` |
| Git | 2.48.1 |

> ⚠️ **Lưu ý CUDA**: CUDA Version hiển thị trong `nvidia-smi` là phiên bản driver hỗ trợ tối đa, không có nghĩa CUDA Toolkit đã được cài đặt. Cần kiểm tra `torch.cuda.is_available()`.

---

## 🚀 Cài đặt

### Yêu cầu

```
Python 3.12.x (hoặc 3.10 - 3.12)
NVIDIA GPU (khuyến nghị 4GB+ VRAM)
Git
```

### Local Development (Windows)

```bash
# Clone repository
git clone <repository-url>
cd AI-Vision-System

# Tạo virtual environment
python -m venv venv
venv\Scripts\activate   # Windows

# Cài đặt dependencies
pip install -r requirements.txt

# Sao chép file cấu hình
copy .env.example .env
# Chỉnh sửa .env theo cấu hình của bạn
```

### Ubuntu GPU Server

```bash
# Xem hướng dẫn chi tiết
cat docs/UBUNTU_DEPLOYMENT.md
bash scripts/setup_ubuntu.sh
```

---

## 📁 Cấu trúc dự án

```
AI-Vision-Project/
├── configs/                    # File cấu hình YAML
├── datasets/                   # Dữ liệu (không commit lên Git)
│   ├── fall_detection/
│   └── hand_gesture/
├── models/                     # Model checkpoints (không commit lên Git)
│   ├── fall_detection/
│   └── hand_gesture/
├── src/                        # Source code chính
│   ├── common/                 # Utilities dùng chung
│   ├── camera/                 # Video input adapter (file, webcam, RTSP)
│   ├── fall_detection/         # Fall detection pipeline
│   ├── hand_gesture/           # Hand gesture pipeline
│   ├── alerts/                 # Alert manager & Telegram notifier
│   └── app/                    # CLI (main.py), Pipeline & Web UI (ui.py)
├── scripts/                    # Training, evaluation, setup scripts
├── tests/                      # Unit tests (12/12 passed)
├── outputs/                    # Kết quả (annotated videos, events)
├── reports/                    # Báo cáo đánh giá
├── docs/                       # Tài liệu dự án
├── .env.example                # Template biến môi trường
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 📦 Di chuyển dự án sang máy khác (Windows / Ubuntu)

**Có thể copy toàn bộ dự án sang bất kỳ máy nào khác (Windows, Ubuntu, macOS) để chạy hoặc tiếp tục train.**

### Những gì ĐƯỢC copy & chạy độc lập
1. **Source code, cấu hình, scripts, docs**: Lấy qua `git clone https://github.com/lekimdung1-cmd/AI-Vision-Project.git` (hoặc copy thư mục dự án).
2. **Thư mục `models/` và file weights `yolo11n-pose.pt`**:
   - `models/fall_detection/fall_rf.pkl` (93.02% F1) và `fall_lstm.pth`
   - `models/hand_gesture/gesture_mlp.pkl` (89.05% Macro F1), `gesture_rf.pkl`, `label_encoder.pkl`, `feature_scaler.pkl`, `hand_landmarker.task`
   - `yolo11n-pose.pt`
   *(Các file model này hoàn toàn độc lập với máy ảo, copy sang Windows hay Ubuntu khác đều nạp và chạy trực tiếp.)*
3. **Báo cáo & dữ liệu đã xử lý** (nếu cần): `reports/` và `datasets/*/processed/`.
4. **Cấu hình riêng (`.env`)**: Tự tạo lại từ `.env.example` trên máy mới (điền `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` nếu bật cảnh báo Telegram).

### Những gì KHÔNG ĐƯỢC copy sang máy khác
- ❌ **Không copy thư mục `venv/`** (môi trường ảo Python gắn với OS và đường dẫn cục bộ của máy cũ). Trên máy mới, luôn tạo `venv` mới rồi chạy `pip install -r requirements.txt` (hoặc `requirements-ubuntu.txt` trên Linux).
- ❌ **Không copy thư mục hệ thống bên ngoài dự án** (như `/opt/pcvs-demo` hay `/opt/vvs-admin`).

### Lệnh cài đặt & chạy nhanh trên máy mới
```bash
# 1. Lấy code + tạo venv mới
git clone https://github.com/lekimdung1-cmd/AI-Vision-Project.git
cd AI-Vision-Project
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux: source venv/bin/activate
pip install -r requirements.txt

# 2. Copy thư mục models/ và yolo11n-pose.pt từ máy cũ vào thư mục dự án
# (Ví dụ từ PowerShell Windows lấy từ VM):
# scp -P 3322 -r hoapnn@14.241.123.56:~/AI-Vision-Project/models .
# scp -P 3322 hoapnn@14.241.123.56:~/AI-Vision-Project/yolo11n-pose.pt .

# 3. Chạy thử nghiệm
pytest -v tests/
python src/app/main.py --input 0 --mode both             # Chạy webcam (Windows/Desktop)
# Hoặc chạy giao diện Web:
# pip install streamlit && streamlit run src/app/ui.py
```

---

## 🗺 Lộ trình phát triển

| Milestone | Nội dung | Trạng thái |
|-----------|----------|-----------|
| M1 | Research & Environment Setup | ✅ Hoàn thành |
| M2 | Dataset Preparation | ✅ Hoàn thành (GMDCSA-24 & HaGRID) |
| M3 | Hand Gesture Module | ✅ Hoàn thành (`89.05%` Macro F1) |
| M4 | Fall Detection Module | ✅ Hoàn thành (`93.02%` F1) |
| M5 | Ubuntu VM Training | ✅ Hoàn thành (trên Ubuntu CPU VM) |
| M6 | Integration & Deployment | ✅ Hoàn thành (CLI + Web UI + Telegram + RTSP) |

Xem chi tiết: [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) | [`docs/EXECUTIVE_REPORT.md`](docs/EXECUTIVE_REPORT.md)

---

## 📚 Tài liệu

| File | Mô tả |
|------|-------|
| [`docs/EXECUTIVE_REPORT.md`](docs/EXECUTIVE_REPORT.md) | **Báo cáo tổng kết & đánh giá (dành cho sếp/người hướng dẫn)** |
| [`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md) | Tổng quan dự án |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Kiến trúc hệ thống |
| [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) | Lộ trình 6 milestone |
| [`docs/REFERENCE_PROJECT_ANALYSIS.md`](docs/REFERENCE_PROJECT_ANALYSIS.md) | Phân tích 5 repository tham khảo |
| [`docs/TECHNOLOGY_COMPARISON.md`](docs/TECHNOLOGY_COMPARISON.md) | So sánh công nghệ |
| [`docs/DATASET_GUIDE.md`](docs/DATASET_GUIDE.md) | Hướng dẫn dataset |
| [`docs/LICENSES_AND_ATTRIBUTION.md`](docs/LICENSES_AND_ATTRIBUTION.md) | Giấy phép và attribution |
| [`docs/UBUNTU_DEPLOYMENT.md`](docs/UBUNTU_DEPLOYMENT.md) | Hướng dẫn deploy Ubuntu |

---

## ⚖️ License

Dự án này đang trong giai đoạn phát triển. Xem [`docs/LICENSES_AND_ATTRIBUTION.md`](docs/LICENSES_AND_ATTRIBUTION.md) để biết thông tin giấy phép của các dependency.

> **Lưu ý AGPL-3.0**: Ultralytics YOLO được cấp phép AGPL-3.0. Nếu có ý định phát hành sản phẩm thương mại, cần đánh giá kỹ điều kiện này hoặc xem xét các giải pháp thay thế.

---

*Cập nhật lần cuối: 2026-11-30*
