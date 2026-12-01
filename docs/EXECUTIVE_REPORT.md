# Báo cáo Tổng kết & Đánh giá Dự án
## AI Vision System – Fall Detection & Hand Gesture Recognition

> Tài liệu tóm tắt kiến trúc, kết quả huấn luyện, kiểm thử thực tế và khả năng triển khai của hệ thống phục vụ công tác đánh giá và nghiệm thu.

---

## 1. Mục tiêu & Phạm vi đã hoàn thành

Dự án xây dựng hệ thống Computer Vision gồm **2 module AI độc lập** tích hợp vào **hệ thống cảnh báo thời gian thực**:

1. **Module A – Fall Detection (Phát hiện té ngã)**:
   - Phát hiện người và theo dõi đa đối tượng xuyên suốt các khung hình (`YOLO11-Pose` + `BoT-SORT`).
   - Trích xuất 17 điểm khớp cơ thể (COCO Keypoints) và đặc trưng động học (góc nghiêng thân người, tỷ lệ khung bao, độ cao hông, vận tốc rơi, vận tốc góc).
   - Kết hợp mô hình Machine Learning trên chuỗi thời gian 15 frames (`fall_rf.pkl`) với `FallStateMachine` 4 trạng thái (`NORMAL` → `POSSIBLE_FALL` → `FALL_CONFIRMED` → `RECOVERING`).
   - **Phân biệt ngã thật với nằm nghỉ sẵn**: Bắt buộc có pha chuyển động rơi (`has_fall_motion`) và duy trì tư thế `>= 0.5 giây` trước khi xác nhận cảnh báo.

2. **Module B – Hand Gesture Recognition (Nhận diện cử chỉ tay & Gọi khẩn cấp)**:
   - Trích xuất 21 điểm khớp bàn tay 3D (`MediaPipe Hand Landmarker`), chuẩn hóa bất biến vị trí/tỷ lệ và tính vector **78 đặc trưng hình học**.
   - Phân loại 6 lớp: `OPEN_PALM`, `FIST`, `THUMBS_UP`, `POINTING`, `OK_SIGN`, và `UNKNOWN` (tự từ chối khi độ tin cậy `< 0.70`).
   - **Cơ chế gọi khẩn cấp (`EMERGENCY_GESTURE`)**: Chỉ kích hoạt cảnh báo khi người dùng giơ `OPEN_PALM` rõ nét (`confidence >= 0.75`) và **giữ liên tục `>= 1.5 giây`**, tránh vẫy tay nhầm.

3. **Module C – Alert System, Giao diện & Triển khai**:
   - Ghi nhận sự kiện kèm `timestamp`, `camera_id`, `person_id`, `confidence`, ảnh chụp minh chứng (`.jpg`), chống gửi lặp (`cooldown 30s`), xuất báo cáo `JSON` và `CSV`.
   - Tích hợp **gửi cảnh báo Telegram bất đồng bộ** (không làm khựng luồng video).
   - Hỗ trợ đầu vào **Video file**, **Webcam (`0`)**, **Camera IP RTSP** (tự động kết nối lại khi rớt mạng), chạy qua **CLI** (`src/app/main.py`) hoặc **Giao diện Web Streamlit** (`src/app/ui.py`).

---

## 2. Nguồn dữ liệu & Bản quyền (Free License)

| Module | Bộ dữ liệu | License | Quy mô sử dụng | Chia tập (Chống Data Leakage) |
|--------|-----------|---------|----------------|------------------------------|
| **Fall Detection** | **GMDCSA-24** | **CC BY 4.0** ✅ | 4 Subjects (~160 video Fall & ADL) | Train: `Subject 1, 2` (5,340 windows)<br>Val: `Subject 4` (2,714 windows)<br>Test: `Subject 3` (2,639 windows / 43 video) |
| **Hand Gesture** | **HaGRID** (sample 384p) | **CC BY-SA 4.0** ✅ | 1,500 mẫu (250 mẫu × 6 lớp) | Train: 900 (`s0, s1, s2`)<br>Val: 300 (`s3`)<br>Test: 300 (`s4`) |

> *(Lưu ý mã nguồn thư viện: OpenCV, MediaPipe dùng **Apache 2.0**; scikit-learn, PyTorch dùng **BSD-3-Clause**; Ultralytics YOLO dùng **AGPL-3.0** — miễn phí cho học tập/nghiên cứu hoặc mã nguồn mở, nếu đóng gói sản phẩm thương mại đóng nguồn cần đánh giá mua Enterprise License hoặc thay thế detector.)*

---

## 3. Kết quả Đánh giá trên Tập Test Độc lập

### 3.1. Module Fall Detection (Test trên `Subject 3` – 43 video chưa từng thấy khi train)

| Mô hình | Accuracy | Precision | Recall | F1-score | TP / FP / TN / FN | Tỷ lệ bỏ sót |
|---------|----------|-----------|--------|----------|-------------------|-------------|
| Baseline Geometric (Rule-based) | 79.07% | 80.00% | 76.19% | 78.05% | 16 / 4 / 18 / 5 | 23.81% |
| PyTorch LSTM (`fall_lstm.pth`) | 83.72% | 75.00% | **100.00%** | 85.71% | 21 / 7 / 15 / 0 | **0.00%** |
| PyTorch ST-GCN (`fall_stgcn.pth`) | 90.70% | 84.00% | **100.00%** | 91.30% | 21 / 4 / 18 / 0 | **0.00%** |
| Random Forest (`fall_rf.pkl`) | **93.02%** | **90.91%** | 95.24% | 93.02% | 20 / 2 / 20 / 1 | 4.76% |
| **Ensemble (`RF + ST-GCN`)** ⭐ | **93.02%** | 87.50% | **100.00%** | **93.33%** | **21 / 3 / 19 / 0** | **0.00%** |

**Nhận xét kỹ thuật**:
- **ST-GCN** vượt trội rõ rệt so với LSTM (`91.30%` vs `85.71% F1`, `FP` giảm từ `7 → 4`, giữ nguyên **0% bỏ sót**).
- **Ensemble (`RF + ST-GCN`)** kết hợp thống kê động học của Random Forest với đồ thị 17 khớp của ST-GCN đạt kết quả cao nhất (**93.33% F1**, **100% Recall / 0% bỏ sót** — bắt trọn 21/21 ca ngã mà chỉ 3 ca báo nhầm trên 22 video bình thường), được chọn làm cấu hình mặc định trong `fall_config.yaml`.

### 3.2. Module Hand Gesture (Test trên `hagrid_s4` – 300 mẫu, 6 lớp)

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 | Ghi chú |
|---------|----------|----------------|-------------|----------|---------|
| Random Forest (`gesture_rf.pkl`) | 88.33% | 88.58% | 88.33% | 88.41% | Tốc độ rất nhanh |
| **MLP (`gesture_mlp.pkl`)** ⭐ | **89.00%** | **89.30%** | **89.00%** | **89.05%** | **Được chọn làm mặc định** |

**Chi tiết F1-score từng lớp của `gesture_mlp.pkl` trên tập Test**:
- `OK_SIGN`: **96.97%**
- `OPEN_PALM` *(Cử chỉ gọi khẩn cấp)*: **92.16%**
- `FIST`: **90.20%**
- `POINTING`: **87.50%**
- `THUMBS_UP`: **87.50%**
- `UNKNOWN`: **80.00%**

---

## 4. Kết quả Kiểm thử Hệ thống (Verification)

| Hạng mục kiểm thử | Kết quả | Chi tiết |
|-------------------|---------|----------|
| **Unit Tests (`pytest -v tests/`)** | ✅ **12 / 12 PASSED** | Kiểm tra chuẩn hóa, 78 features, missing keypoints, chống báo nhầm nằm yên sẵn, giữ cử chỉ `1.5s`, cooldown & JSON/CSV. |
| **End-to-End Video (`--mode both`)** | ✅ **Hoạt động ổn định** | Xử lý 114 frames `Subject 3/Fall/01.mp4`, phát hiện `FALL_CONFIRMED`, lưu ảnh minh chứng và xuất `events.json` / `events.csv`. |
| **Kết nối Camera IP RTSP** | ✅ **Đã kết nối thực tế** | Đọc thành công luồng RTSP Hikvision (`10.0.0.132:554`) qua giao thức TCP. |
| **Tính di động (Portability)** | ✅ **Windows & Ubuntu** | Source code và toàn bộ `models/` có thể copy sang máy khác chạy độc lập (chỉ cần tạo `venv` mới trên máy đích). |

---

## 5. Hạn chế hiện tại & Hướng phát triển tiếp theo

1. **Hạ tầng máy ảo huấn luyện**: VM Ubuntu được cấp là CPU-only (`4 vCPU`, không có GPU) và ổ đĩa `/` còn hạn chế (`~4.4 GB` trống). Để chạy nhiều luồng camera ở FPS cao (`25–30+ FPS`), cần triển khai trên máy có GPU NVIDIA (như máy local `RTX 3050` hoặc server có GPU).
2. **Dữ liệu mở rộng**:
   - Có thể gộp thêm dữ liệu `CAUCAFall` (CC BY 4.0 — script `extract_pose_dataset.py` đã hỗ trợ sẵn cờ `--caucafall`) để huấn luyện LSTM đạt độ tổng quát cao hơn.
   - Với Hand Gesture, nếu gắn camera treo cao góc nghiêng, nên thu thập thêm 50–100 mẫu đúng góc camera thực tế bằng `scripts/collect_gesture_data.py` để tinh chỉnh thêm độ chính xác.

---

*Báo cáo được tạo từ kết quả chạy và đánh giá thực tế của dự án AI Vision System.*
