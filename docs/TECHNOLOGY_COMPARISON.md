# docs/TECHNOLOGY_COMPARISON.md
# So sánh Công nghệ – AI Vision System

> Tài liệu này so sánh các lựa chọn công nghệ cho từng thành phần của hệ thống
> và giải thích lý do chọn công nghệ nào.

---

## 1. POSE ESTIMATION – Ước tính tư thế cơ thể

### Các lựa chọn

| Tiêu chí | YOLO Pose (Ultralytics) | OpenPose | MMPose | MediaPipe Pose |
|----------|------------------------|---------|--------|---------------|
| **Keypoints** | 17 (COCO) | 18/25 | 17-133 | 33 |
| **Speed (FPS)** | 30-100+ | 5-15 | 10-30 | 20-30 |
| **Accuracy** | Tốt | Rất tốt | Rất tốt | Tốt |
| **VRAM 4GB** | ✅ Phù hợp | ⚠️ Khó | ⚠️ Tùy model | ✅ Phù hợp |
| **Installation** | Rất dễ (pip) | Rất khó | Trung bình | Dễ (pip) |
| **Multi-person** | ✅ | ✅ | ✅ | ⚠️ 2 hands/1 body |
| **Tracking built-in** | ✅ BoT-SORT | ❌ | ❌ | ❌ |
| **License** | AGPL-3.0 | MIT-like | Apache 2.0 | Apache 2.0 |
| **Active maintenance** | ✅ Rất active | ⚠️ Chậm lại | ✅ Active | ✅ Active |
| **Community** | Rất lớn | Lớn | Trung bình | Lớn |

### Quyết định: **YOLO Pose (Ultralytics)**

**Lý do:**
1. Dễ cài đặt nhất – đã có trong môi trường hiện tại
2. Tracking (BoT-SORT) tích hợp sẵn → không cần thêm dependency
3. Real-time performance tốt với VRAM 4GB
4. Community lớn, documentation đầy đủ
5. Hỗ trợ nhiều model size (nano → extra-large) → linh hoạt với VRAM

**Rủi ro cần theo dõi:**
- AGPL-3.0: Nếu sau này muốn commercial deployment → cần xem xét lại
- Ultralytics 8.0.26 đang cài là phiên bản cũ (không hỗ trợ YOLO11) → cần kiểm tra update

---

## 2. PERSON TRACKING – Theo dõi người

### Các lựa chọn

| Tiêu chí | BoT-SORT (Ultralytics) | ByteTrack | DeepSORT | SORT |
|----------|----------------------|----------|---------|------|
| **Tích hợp Ultralytics** | ✅ Built-in | ✅ Built-in | ❌ | ❌ |
| **Re-identification** | ✅ | ⚠️ | ✅ | ❌ |
| **Occlusion handling** | Tốt | Tốt | Tốt | Yếu |
| **Speed** | Nhanh | Rất nhanh | Chậm hơn | Rất nhanh |
| **Installation** | ✅ Included | ✅ Included | Thêm dependency | Đơn giản |
| **VRAM** | Thấp | Thấp | Thêm model | Không cần |

### Quyết định: **BoT-SORT (tích hợp Ultralytics)**

**Lý do:**
- Không cần cài thêm package
- Performance tốt
- Fallback: ByteTrack (cũng built-in) nếu gặp vấn đề

---

## 3. HAND LANDMARK DETECTION – Phát hiện điểm khớp bàn tay

### Các lựa chọn

| Tiêu chí | MediaPipe Hands | OpenCV (Haar) | YOLO Hands | Hand Pose R-CNN |
|----------|----------------|--------------|-----------|----------------|
| **Landmarks** | 21 (3D) | ❌ | ❌ | 21 |
| **Speed** | Rất nhanh | Nhanh | Nhanh | Chậm |
| **Accuracy** | Rất tốt | Thấp | Tốt | Tốt |
| **GPU required** | ❌ (CPU ok) | ❌ | ✅ | ✅ |
| **License** | Apache 2.0 ✅ | Apache 2.0 ✅ | Phụ thuộc | — |
| **Installation** | pip | pip | pip | Phức tạp |
| **Multi-hand** | 2 tay | ❌ | ✅ | ✅ |
| **Community** | Rất lớn | Lớn | Trung bình | Nhỏ |

### Quyết định: **MediaPipe Hand Landmarker**

**Lý do:**
1. 21 landmarks 3D chính xác nhất cho gesture classification
2. Chạy tốt trên CPU → không "cướp" VRAM của YOLO khi chạy song song
3. Apache 2.0 → thân thiện commercial
4. Google official support, documentation xuất sắc

**Lưu ý**: MediaPipe chưa thấy trong Python 3.10 environment → cần cài đặt

---

## 4. GESTURE CLASSIFIER – Bộ phân loại cử chỉ

### Các lựa chọn

| Tiêu chí | Random Forest | MLP (scikit-learn) | SVM | LSTM | CNN 1D |
|----------|-------------|-------------------|-----|------|--------|
| **Data cần** | Ít | Trung bình | Ít | Nhiều | Nhiều |
| **Training time** | Rất nhanh | Nhanh | Nhanh | Chậm | Chậm |
| **Inference time** | Rất nhanh | Rất nhanh | Nhanh | Trung bình | Trung bình |
| **Interpretability** | ✅ Feature importance | ⚠️ | ⚠️ | ❌ | ❌ |
| **Overfitting risk** | Thấp | Trung bình | Thấp | Cao | Cao |
| **Hyperparameters** | Ít | Nhiều | Vài | Nhiều | Nhiều |
| **Static gesture** | ✅ Rất tốt | ✅ Tốt | ✅ Tốt | ⚠️ Overkill | ⚠️ |
| **Dynamic gesture** | ⚠️ Yếu | ⚠️ Yếu | ❌ | ✅ | ✅ |

### Quyết định: **Bắt đầu với Random Forest, so sánh MLP**

**Lý do:**
1. Static gestures là mục tiêu MVP → RF và MLP đều phù hợp
2. RF dễ debug hơn, ít overfitting với dataset nhỏ
3. Training nhanh → iteration cycle ngắn → học nhanh hơn
4. Sau khi có baseline RF → so sánh MLP → chọn tốt hơn
5. Nếu sau này cần Dynamic gesture → thêm LSTM

**Phương trình quyết định:**
```
Phase 1: Random Forest Baseline
Phase 2: MLP để so sánh
Phase 3: Chọn model tốt hơn dựa trên test metrics
Phase 4 (tương lai): Thêm LSTM cho dynamic gestures
```

---

## 5. FALL CLASSIFIER – Bộ phân loại té ngã

### Tiếp cận theo giai đoạn

```
Giai đoạn 1: Rule-based (Kinematic State Machine)
  → Dùng ngay, không cần training
  → Hiểu được logic, dễ debug
  → Baseline để so sánh

Giai đoạn 2: Random Forest trên Keypoint features
  → Frame-level classification
  → Tốc độ nhanh, dễ train
  → Nhược điểm: không có temporal context

Giai đoạn 3: LSTM trên temporal sequences
  → 30-frame sequences
  → Temporal context đầy đủ
  → Cần dataset lớn hơn

Giai đoạn 4 (kết hợp): LSTM + Geometric Score + State Machine
  → Evidence Fusion
  → Giảm false positive tốt nhất
```

### Tại sao cần Evidence Fusion?

| Chỉ dùng một approach | Vấn đề |
|----------------------|--------|
| Chỉ LSTM | Black box, có thể sai với edge cases |
| Chỉ Rule-based | Không generalize, nhiều thresholds cứng nhắc |
| Chỉ RF (frame-level) | Không có temporal context → false positive cao |
| **Fusion (LSTM + Rules + FSM)** | Các approach kiểm tra lẫn nhau → robust hơn |

---

## 6. FRAMEWORK SO SÁNH TỔNG THỂ

### PyTorch vs TensorFlow

| Tiêu chí | PyTorch | TensorFlow/Keras |
|----------|---------|-----------------|
| **Nghiên cứu** | Dominant | Phổ biến |
| **Deployment** | Cải thiện nhiều | Tốt |
| **Debugging** | Dễ (eager mode) | Khó hơn |
| **Community** | Rất lớn | Rất lớn |
| **Đã có trong env** | ✅ PyTorch 2.2.2 | ❌ |

**Quyết định: PyTorch** – đã có sẵn trong môi trường, không cài thêm.

---

## 7. DEPENDENCY VERSIONS ĐÃ XÁC NHẬN

Từ môi trường Python 3.10 hiện tại:

| Package | Version | Trạng thái |
|---------|---------|-----------|
| torch | 2.2.2 | ✅ Đã cài |
| torchvision | 0.17.2 | ✅ Đã cài |
| ultralytics | 8.0.26 | ⚠️ Cũ – cần kiểm tra update |
| opencv-python | 4.9.0.80 | ✅ Đã cài |
| scikit-learn | 1.7.2 | ✅ Đã cài |
| numpy | 1.26.4 | ✅ Đã cài |
| scipy | 1.15.3 | ✅ Đã cài |
| pytorch-lightning | 2.1.3 | ✅ Đã cài |
| mediapipe | ❌ Chưa cài | Cần cài |
| pandas | Chưa kiểm tra | Cần kiểm tra |
| matplotlib | Chưa kiểm tra | Cần kiểm tra |
| seaborn | Chưa kiểm tra | Cần kiểm tra |
| pyyaml | Chưa kiểm tra | Cần kiểm tra |
| tqdm | Chưa kiểm tra | Cần kiểm tra |

### Kế hoạch cập nhật

> **Trước khi cài đặt bất kỳ package nào:**
> 1. Xác định Python interpreter sẽ dùng (3.10 hay 3.13)
> 2. Tạo virtual environment mới
> 3. Kiểm tra `torch.cuda.is_available()`
> 4. Cài mediapipe (tương thích Python 3.10)
> 5. Kiểm tra ultralytics update (8.1+ cho YOLO11)
>
> **Không cài pip trực tiếp vào global Python environment**

---

## 8. PLATFORM COMPATIBILITY – Tương thích đa nền tảng

| Package | Windows 10/11 | Ubuntu 20.04+ | Ghi chú |
|---------|--------------|---------------|---------|
| PyTorch | ✅ | ✅ | Khác build cho CUDA |
| Ultralytics | ✅ | ✅ | — |
| MediaPipe | ✅ (Python 3.8-3.11) | ✅ | Python 3.12+ cần version mới |
| OpenCV | ✅ | ✅ | — |
| scikit-learn | ✅ | ✅ | — |
| BoT-SORT | ✅ (Ultralytics) | ✅ (Ultralytics) | — |

---

*Cập nhật: 2026-11-30 | Người review: AI Vision Team*
