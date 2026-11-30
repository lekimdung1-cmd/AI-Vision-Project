# docs/PROJECT_OVERVIEW.md
# Tổng quan dự án: AI Vision System

> Tài liệu này mô tả mục tiêu, phạm vi và các quyết định thiết kế cấp cao của dự án.

---

## 1. Tên dự án

**AI Vision System – Fall Detection & Hand Gesture Recognition**

---

## 2. Mục tiêu

Xây dựng hệ thống Computer Vision có hai chức năng độc lập:

| Module | Chức năng |
|--------|-----------|
| **Module A** | Fall Detection – Phát hiện người bị té ngã |
| **Module B** | Hand Gesture Recognition – Nhận diện cử chỉ bàn tay |
| **Module C** | Alert System – Hệ thống cảnh báo và ghi nhận sự kiện |

---

## 3. Phạm vi MVP (Minimum Viable Product)

### Module A – Fall Detection

**Đầu vào:**
- Video file (MP4, AVI, v.v.)
- Webcam USB
- (Tương lai) RTSP network stream

**Xử lý:**
- Phát hiện người bằng YOLO Pose (pretrained)
- Trích xuất 17 body keypoints (COCO format)
- Theo dõi người qua nhiều frames (Person Tracking)
- Trích xuất đặc trưng hình học và thời gian
- Phân tích chuỗi chuyển động (Temporal Analysis)
- Xác nhận Fall qua State Machine

**Trạng thái:**
- `NORMAL` – Hoạt động bình thường
- `POSSIBLE_FALL` – Nghi ngờ té ngã
- `FALL_CONFIRMED` – Xác nhận té ngã
- `RECOVERING` – Đang phục hồi

**Đầu ra:**
- Annotation trên frame video
- Cảnh báo khi Fall Confirmed
- JSON/CSV event log

### Module B – Hand Gesture Recognition

**Đầu vào:**
- Video file
- Webcam

**Xử lý:**
- Phát hiện 21 hand landmarks bằng MediaPipe
- Chuẩn hóa tọa độ
- Feature Engineering
- Phân loại cử chỉ bằng ML classifier

**Các cử chỉ được nhận diện:**
| ID | Cử chỉ | Mô tả |
|----|---------|-------|
| 0 | `OPEN_PALM` | Mở bàn tay |
| 1 | `FIST` | Nắm bàn tay |
| 2 | `THUMBS_UP` | Giơ ngón cái |
| 3 | `POINTING` | Chỉ ngón trỏ |
| 4 | `OK_SIGN` | Ký hiệu OK |
| -1 | `UNKNOWN` | Không nhận diện được |

**Đầu ra:**
- Gesture label + confidence score
- Annotation trên frame

### Module C – Alert System

**Mỗi event record:**
```json
{
  "event_id": "uuid",
  "event_type": "FALL_CONFIRMED | GESTURE_DETECTED",
  "timestamp": "ISO-8601",
  "camera_id": "CAM_001",
  "person_id": "track_id nếu có",
  "confidence": 0.0 - 1.0,
  "status": "NEW | ACKNOWLEDGED",
  "evidence_path": "path/to/evidence (nếu được phép)",
  "event_metadata": {}
}
```

---

## 4. Những gì KHÔNG thuộc MVP

- ❌ Web dashboard / UI
- ❌ Cloud upload
- ❌ RTSP streaming (chỉ thiết kế adapter, chưa implement)
- ❌ Multi-camera management
- ❌ Email/SMS notification
- ❌ Dynamic gesture recognition (sẽ làm sau)
- ❌ Fine-tuning YOLO (chỉ dùng pretrained trước)

---

## 5. Người dùng mục tiêu (Target Users)

Dự án phục vụ mục đích **học tập và nghiên cứu**:
- Học Computer Vision, Deep Learning
- Tìm hiểu về Human Pose Estimation
- Thực hành xây dựng ML pipeline hoàn chỉnh

---

## 6. Môi trường kỹ thuật đã kiểm tra

### Local Development (Windows)

| Thông số | Giá trị | Ghi chú |
|----------|---------|---------|
| OS | Windows (x64) | Local Development |
| GPU | NVIDIA GeForce RTX 3050 Laptop | Đã kiểm tra `nvidia-smi` |
| VRAM | 4096 MiB (4 GB) | Thông số quan trọng cho model selection |
| NVIDIA Driver | 566.07 | WDDM mode |
| CUDA Version (Driver) | 12.7 | Hỗ trợ tối đa, chưa cài PyTorch CUDA |
| Python (Active) | **3.12.10** | Microsoft Store (`py -0p` xác nhận chỉ có 3.12) |
| Python 3.10 / 3.13 (cũ) | Không khả dụng | Chỉ còn thư mục `Lib`/`Scripts`, không có `python.exe` |
| PyTorch | Chưa cài | Cần cài bản CUDA (cu121/cu124) vào `venv` mới |
| Ultralytics | Chưa cài (trong 3.12) | Cần cài `>=8.1.0` để hỗ trợ YOLO11 |
| MediaPipe | Chưa cài | Cần cài `>=0.10.14` (tương thích Python 3.12) |
| Git | 2.48.1 | Đã cài |

> ✅ **Python Interpreter đã xác nhận**: Hệ thống sử dụng **Python 3.12.10** (`py -0p`).
>
> ⚠️ **PyTorch & CUDA**: Trong Python 3.12.10 hiện chưa cài `torch`. Cần tạo `venv` riêng cho dự án và cài đặt PyTorch bản CUDA phù hợp (ví dụ `cu121` hoặc `cu124`, tương thích ngược với Driver CUDA 12.7), sau đó kiểm tra `torch.cuda.is_available()`.
>
> ⚠️ **MediaPipe trên Python 3.12**: Cần dùng `mediapipe>=0.10.14` để tương thích với Python 3.12 trên Windows.

### Ubuntu VM (Production/Training)
- Chưa được cấp
- Sẽ kiểm tra đầy đủ khi nhận được

---

## 7. Quyết định thiết kế chính

### 7.1. Tại sao dùng YOLO Pose thay vì OpenPose?

| Tiêu chí | YOLO Pose | OpenPose |
|----------|-----------|---------|
| Tốc độ | Rất nhanh (real-time) | Chậm hơn |
| Accuracy | Tốt cho detection + pose | Tốt hơn về joint accuracy |
| Dễ cài đặt | Rất dễ (pip install) | Phức tạp hơn |
| VRAM 4GB | Phù hợp (nano/small models) | Yêu cầu nhiều hơn |
| Active maintenance | ✅ Ultralytics | ⚠️ Ít active hơn |

**Quyết định**: Dùng YOLO Pose (thông qua Ultralytics) vì phù hợp với VRAM 4GB và dễ tích hợp.

### 7.2. Tại sao dùng MediaPipe cho Hand Gesture?

- MediaPipe cung cấp 21 landmarks chính xác với tốc độ cao
- Apache 2.0 license – thân thiện cho cả nghiên cứu và thương mại
- Chạy tốt trên CPU, không cần GPU riêng
- Official support từ Google

### 7.3. Tại sao bắt đầu với Random Forest thay vì Deep Learning?

- Dataset ban đầu nhỏ → Random Forest hiệu quả hơn
- Dễ interpret kết quả
- Training nhanh, iteration cycle ngắn
- Cơ sở so sánh (baseline) rõ ràng
- Sau khi có nhiều data hơn sẽ so sánh với MLP và LSTM

### 7.4. VRAM 4GB – Ảnh hưởng đến model selection

| Model | VRAM cần | Phù hợp |
|-------|----------|---------|
| yolo11n-pose | ~1.5GB | ✅ |
| yolo11s-pose | ~2GB | ✅ |
| yolo11m-pose | ~3GB | ✅ |
| yolo11l-pose | ~4GB+ | ⚠️ Giới hạn |
| yolo11x-pose | ~6GB+ | ❌ |

**Quyết định**: Bắt đầu với `yolo11n-pose` hoặc `yolo11s-pose`, đánh giá trước khi thử model lớn hơn.

---

## 8. Giải thích thuật ngữ quan trọng

| Thuật ngữ | Giải thích |
|-----------|-----------|
| **Computer Vision (CV)** | Lĩnh vực AI giúp máy tính "nhìn" và hiểu hình ảnh/video |
| **Pose Estimation** | Xác định vị trí các khớp cơ thể người trong ảnh |
| **Keypoints** | Các điểm khớp cơ thể (vai, khuỷu tay, cổ tay, v.v.) |
| **Landmarks** | Các điểm đặc trưng (tương tự keypoints, dùng nhiều trong hand/face) |
| **Bounding Box** | Hình chữ nhật bao quanh đối tượng được phát hiện |
| **Confidence Score** | Độ tin cậy của dự đoán (0.0 → 1.0) |
| **Temporal Analysis** | Phân tích dữ liệu theo chuỗi thời gian |
| **State Machine (FSM)** | Hệ thống chuyển trạng thái có logic rõ ràng |
| **Feature Engineering** | Tạo các đặc trưng có ý nghĩa từ dữ liệu thô |
| **Inference** | Chạy model đã train để dự đoán trên dữ liệu mới |
| **Pretrained Model** | Model đã được train sẵn trên dataset lớn |
| **Fine-tuning** | Tiếp tục train pretrained model trên dataset riêng |
| **VRAM** | Video RAM – bộ nhớ GPU |
| **CUDA** | Nền tảng tính toán song song của NVIDIA |
| **AGPL-3.0** | Giấy phép copyleft mạnh, yêu cầu public source khi distribute |

---

*Cập nhật: 2026-11-30 | Phase: 1 – Research & Planning*
