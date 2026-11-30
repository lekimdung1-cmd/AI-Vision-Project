# docs/IMPLEMENTATION_PLAN.md
# Lộ trình Thực hiện – 6 Milestone

> Mỗi milestone phải hoàn thành đầy đủ trước khi chuyển sang milestone tiếp theo.
> **Không được bỏ qua milestone hoặc song song thực hiện khi chưa có kết quả kiểm chứng.**

---

## Trạng thái hiện tại

| Milestone | Tên | Trạng thái | Ngày bắt đầu |
|-----------|-----|-----------|--------------|
| M1 | Research & Environment | ✅ Research xong (Hoãn cài AI nặng trên Windows) | 2026-11-30 |
| **M2** | Dataset Preparation & Core Logic | 🔄 Đang thực hiện (Code & Dataset Engineering) | 2026-11-30 |
| M3 | Hand Gesture Module | ⏳ Chờ môi trường thực thi / M2 | — |
| M4 | Fall Detection Module | ⏳ Chờ môi trường thực thi / M2 | — |
| M5 | Ubuntu VM Training | ⏳ Chờ cấp phát VM | — |
| M6 | Integration & Deployment | ⏳ Chờ M3+M4+M5 | — |

> 📌 **Chiến lược cập nhật**: Tạm hoãn cài PyTorch/CUDA/YOLO/TensorFlow trên Windows. Tập trung hoàn thiện source code portable (chạy được cả Windows và Ubuntu), logic xử lý, dataset pipeline, và unit tests; việc cài đặt nặng và huấn luyện chính thức sẽ thực hiện trên **Ubuntu GPU VM** sau khi kiểm tra cấu hình thực tế của VM.

---

## MILESTONE 1 – Research & Environment Setup

### Mục tiêu

Nắm vững môi trường phát triển, hiểu kiến trúc các hệ thống tham khảo, và thiết kế kiến trúc tổng thể cho dự án.

### Tasks

#### 1.1 Environment Audit ✅

- [x] Kiểm tra OS
- [x] Kiểm tra GPU (nvidia-smi)
- [x] Xác định GPU model và VRAM
- [x] Kiểm tra NVIDIA Driver version
- [x] Xác định Python versions đã cài
- [x] Kiểm tra Git
- [x] Kiểm tra packages đã cài (xác nhận Python 3.12.10 chưa cài `torch`)
- [x] Xác nhận Python interpreter sẽ dùng (`Python 3.12.10` qua `py -0p`)
- [ ] **Bước tiếp theo**: Tạo virtual environment (`venv`) từ Python 3.12.10
- [ ] **Bước tiếp theo**: Cài đặt PyTorch CUDA + dependencies và xác nhận `torch.cuda.is_available()`

#### 1.2 Reference Research ✅

- [x] Nghiên cứu Ref 1 (YOLO11 + BoT-SORT + LSTM)
- [x] Nghiên cứu Ref 2 (YOLO Pose + State Machine)
- [x] Nghiên cứu Ref 3 (OpenPose + Random Forest)
- [x] Nghiên cứu Ref 4 (GestureFlow – MediaPipe + RF)
- [x] Nghiên cứu Ref 5 (HandGestureRecognition – MediaPipe + MLP)
- [ ] Clone các repository vào `references/upstream/` (tùy chọn, cần xác nhận)

#### 1.3 Documentation ✅

- [x] Tạo `docs/PROJECT_OVERVIEW.md`
- [x] Tạo `docs/REFERENCE_PROJECT_ANALYSIS.md`
- [x] Tạo `docs/TECHNOLOGY_COMPARISON.md`
- [x] Tạo `docs/ARCHITECTURE.md`
- [x] Tạo `docs/IMPLEMENTATION_PLAN.md` (file này)
- [x] Tạo `docs/DATASET_GUIDE.md`
- [x] Tạo `docs/LICENSES_AND_ATTRIBUTION.md`
- [x] Tạo `docs/UBUNTU_DEPLOYMENT.md`

#### 1.4 Project Structure ✅

- [x] Tạo cấu trúc thư mục
- [x] Tạo `.gitignore`
- [x] Tạo `.env.example`
- [x] Tạo `README.md`
- [x] Tạo `requirements.txt`
- [ ] Tạo `configs/fall_config.yaml`
- [ ] Tạo `configs/gesture_config.yaml`
- [ ] Tạo `configs/system_config.yaml`
- [ ] Tạo `references/REFERENCE_README.md`
- [ ] Tạo `.gitkeep` files trong thư mục rỗng

#### 1.5 Risk Assessment ✅

- [x] Xác định các rủi ro kỹ thuật
- [x] Đề xuất giải pháp

### Expected Output

| Deliverable | Trạng thái |
|------------|-----------|
| Environment audit report | ✅ |
| Reference analysis docs | ✅ |
| Architecture docs | ✅ |
| Project skeleton (dirs + files) | ✅ |
| Risk register | ✅ (trong file này) |
| requirements.txt | ⏳ |

### Acceptance Criteria

- [ ] Python interpreter được xác định và `torch.cuda.is_available()` trả về True/False rõ ràng
- [ ] Virtual environment tạo thành công
- [ ] Có thể `import torch`, `import cv2` trong venv
- [ ] MediaPipe có thể cài vào venv
- [ ] Toàn bộ docs được review và approve
- [ ] Git repository có initial commit

### Việc tiếp theo sau M1

1. Xác nhận Python interpreter (cần người dùng kiểm tra)
2. Tạo virtual environment
3. Xác nhận CUDA availability
4. Tạo requirements.txt chính thức
5. Initial git commit

---

## MILESTONE 2 – Dataset Preparation

### Mục tiêu

Có dataset sẵn sàng cho việc training cả hai module. Dataset phải có chất lượng tốt, được chia đúng cách và có documentation đầy đủ.

### Tasks

#### 2.1 Hand Gesture Dataset

**Mục tiêu**: Thu thập ~200-500 mẫu mỗi gesture từ ít nhất 3 người

```
Thu thập data:
├── Chạy scripts/collect_gesture_data.py
├── Thu thập từ 3+ người (subject_id khác nhau)
├── Mỗi người × 5 gestures × ~50-100 mẫu
├── Nhiều góc tay, ánh sáng, khoảng cách
└── Lưu: landmarks + features + label + subject_id + session_id
```

**Kế hoạch chia data:**
```
Chia theo Subject (không phải ngẫu nhiên từng frame):
  - Train: Subject 1, 2
  - Validation: Subject 3
  - Test: Subject mới (chưa xuất hiện trong train)
  
Lý do: Tránh data leakage – model không được "nhìn thấy" người test trước
```

**Output files:**
```
datasets/hand_gesture/
├── raw/
│   └── session_xxx/        # Raw landmark CSV
├── processed/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
└── annotations/
    └── metadata.json       # Subject, session info
```

#### 2.2 Fall Detection Dataset

**Nguồn dữ liệu (cần xác nhận license trước khi tải):**

| Dataset | URL | License | Dung lượng ước tính |
|---------|-----|---------|---------------------|
| GMDCSA-24 | Zenodo | CC BY | ~2-5 GB |
| Le2i Fall | Kaggle/univ | Research only | ~3-8 GB |
| UR Fall | ur.edu.pl | CC BY-NC-SA 4.0 | ~2-4 GB |

> ⚠️ **KHÔNG tải dataset trước khi người dùng xác nhận license và dung lượng có thể chấp nhận.**

**Kế hoạch xử lý:**
```
Với mỗi video:
  1. Chạy YOLO Pose → extract keypoints
  2. Lưu: frame_id, track_id, 17×(x,y,conf), label, video_id, timestamp
  3. Tạo sequences 30 frames với overlap
  4. Label: NORMAL, FALLING, FALLEN

Chia data:
  - Train: Video từ environment A, B
  - Validation: Video từ environment C
  - Test: Video từ environment D (chưa xuất hiện)
  
Không chia ngẫu nhiên từng frame!
```

#### 2.3 Data Quality Checks

```
Kiểm tra:
  □ Class balance (không quá mất cân bằng)
  □ Keypoint confidence distribution
  □ Missing keypoints percentage
  □ Video quality issues
  □ Annotation consistency
  □ No data leakage giữa train/val/test
```

### Expected Output

- `datasets/hand_gesture/processed/train.csv` – Features + labels
- `datasets/fall_detection/processed/sequences_train.npy` – 30-frame sequences
- `docs/DATASET_GUIDE.md` với số lượng mẫu thực tế
- Plots: class distribution, keypoint confidence histograms

### Acceptance Criteria

- [ ] Hand gesture: ≥ 100 mẫu/gesture, ≥ 3 subjects
- [ ] Fall detection: Có ≥ 1 video dataset với license rõ ràng
- [ ] Chia train/val/test đúng cách (không data leakage)
- [ ] Có data quality report
- [ ] Script thu thập data chạy được

---

## MILESTONE 3 – Hand Gesture Module

### Mục tiêu

Xây dựng pipeline Hand Gesture Recognition hoàn chỉnh, có thể chạy real-time và đạt kết quả kiểm thử trên test set.

### Tasks

#### 3.1 Core Implementation

```
src/hand_gesture/
├── hand_landmarker.py      # MediaPipe wrapper
├── normalizer.py           # Landmark normalization
├── feature_extractor.py    # Feature engineering
└── gesture_classifier.py  # RF + MLP + predictor
```

#### 3.2 Training Pipeline

```
Thứ tự thực hiện:
1. scripts/train_gesture.py với Random Forest
2. Đánh giá trên val set → chỉnh hyperparameters
3. Train MLP để so sánh
4. Báo cáo so sánh RF vs MLP
5. Chọn model tốt hơn
6. Đánh giá CUỐI CÙNG trên test set (chỉ 1 lần)
7. Lưu: model + label_encoder + scaler + config
```

#### 3.3 Evaluation

```
Metrics cần báo cáo:
├── Accuracy (overall)
├── Precision, Recall, F1 per class
├── Macro F1
├── Confusion Matrix
├── Inference latency (ms/frame)
└── FPS trên webcam
```

#### 3.4 Testing

```
Unit tests:
  - test_normalizer.py: Kiểm tra wrist = (0,0,0) sau normalize
  - test_feature_extractor.py: Shape và range của features
  - test_gesture_classifier.py: Load model và predict
  
Integration test:
  - test_gesture_pipeline.py: End-to-end với test frames
```

### Expected Output

- Trained model: `models/hand_gesture/gesture_classifier_rf.pkl`
- Evaluation report: `reports/hand_gesture/evaluation_report.md`
- Real-time demo: `python scripts/run_gesture_demo.py`

### Acceptance Criteria

- [ ] Accuracy ≥ 80% trên test set (mục tiêu, không phải guarantee)
- [ ] Inference latency < 50ms/frame
- [ ] Chạy real-time webcam không bị crash
- [ ] UNKNOWN được xử lý đúng (không predict class khi confidence thấp)
- [ ] Tất cả unit tests pass
- [ ] Code review: type hints, docstrings, logging

---

## MILESTONE 4 – Fall Detection Module

### Mục tiêu

Xây dựng pipeline Fall Detection với State Machine hoạt động đúng. Giảm thiểu false positives và false negatives.

### Tasks

#### 4.1 Core Implementation

```
src/fall_detection/
├── pose_estimator.py       # YOLO Pose wrapper
├── person_tracker.py       # BoT-SORT wrapper
├── feature_extractor.py    # Kinematic features
├── geometric_scorer.py     # Rule-based scoring
├── fall_classifier.py      # ML classifier
└── state_machine.py        # FSM implementation
```

#### 4.2 Development Sequence

```
Bước 1: YOLO Pose inference test
  → Chạy trên 1 video test
  → Visualize keypoints
  → Xác nhận chất lượng

Bước 2: Tracking test
  → Mỗi người có stable track_id
  → Xử lý người ra/vào frame

Bước 3: Geometric Scorer (rule-based baseline)
  → Test trên các video fall và non-fall
  → Đánh giá precision/recall
  → Điều chỉnh thresholds

Bước 4: State Machine
  → Test transitions
  → Test dwell time
  → Test cooldown

Bước 5: (Nếu có dataset đủ lớn) RF Classifier
  → Train trên extracted features
  → So sánh với geometric baseline

Bước 6: (Sau M5) LSTM
  → Train trên sequences
  → Evidence fusion
```

#### 4.3 Testing Edge Cases

```
Edge cases phải test:
  □ Người ngồi xuống từ từ
  □ Người cúi xuống nhặt đồ
  □ Người nằm xuống cố ý nghỉ
  □ Người bước ra ngoài frame
  □ 2+ người trong frame
  □ Keypoints bị occlusion (che khuất)
  □ Video blur / ánh sáng yếu
  □ Góc camera không thuận lợi
```

#### 4.4 Evaluation

```
Event-level metrics (quan trọng nhất):
  - True Positives: Fall events detected
  - False Positives: Non-fall events flagged as fall
  - False Negatives: Fall events missed
  - Detection Delay: Thời gian từ fall đến alert (seconds)
  - False Alarms per Hour

Frame-level metrics:
  - Per-class accuracy, precision, recall, F1
  - Confusion matrix
```

### Acceptance Criteria

- [ ] Phát hiện đúng ít nhất 80% fall events trong test videos
- [ ] False alarm rate < 2 per hour (mục tiêu)
- [ ] Không xác nhận Fall dựa trên 1 frame đơn lẻ
- [ ] State Machine transitions logic đúng
- [ ] Cooldown hoạt động đúng
- [ ] Chạy ≥ 10 FPS trên GPU

---

## MILESTONE 5 – Ubuntu VM Training

> **ĐIỀU KIỆN**: Chờ máy ảo Ubuntu được cấp phát.

### Setup Checklist

```
Khi nhận VM, thực hiện theo thứ tự:
  □ SSH vào VM: ssh user@<ip>
  □ nvidia-smi: Kiểm tra GPU và VRAM
  □ cat /proc/cpuinfo: Kiểm tra CPU
  □ free -h: Kiểm tra RAM
  □ df -h: Kiểm tra disk
  □ cat /etc/os-release: Xác nhận Ubuntu version
  □ nvidia-smi: Kiểm tra NVIDIA Driver
  □ python3 --version: Kiểm tra Python
  □ pip3 --version: Kiểm tra pip
  □ Quyết định dùng venv hay conda
  □ Tạo môi trường Python mới
  □ Cài PyTorch với CUDA support phù hợp
  □ torch.cuda.is_available(): Kiểm tra CUDA
  □ Cài các dependencies khác
  □ Transfer source code (git clone / scp)
  □ Transfer approved datasets
  □ Chạy test smoke test
```

### Training Plan

```
Thứ tự train trên Ubuntu:
1. Gesture RF baseline (nhanh, kiểm tra setup)
2. Gesture MLP
3. Fall Detection feature extraction từ dataset
4. Fall Detection RF baseline
5. (Nếu dataset đủ) Fall Detection LSTM
6. Đánh giá tất cả trên test sets
7. Lưu best models + checkpoints
8. Download về local để integration
```

### Acceptance Criteria

- [ ] GPU được nhận diện và CUDA hoạt động
- [ ] Tất cả training scripts chạy không lỗi
- [ ] Kết quả training được log đầy đủ
- [ ] Model checkpoints được lưu và có thể load
- [ ] Evaluation reports đầy đủ

---

## MILESTONE 6 – Integration & Deployment

### Mục tiêu

Tích hợp hai module thành hệ thống hoàn chỉnh, kiểm thử end-to-end và tạo tài liệu cuối dự án.

### Tasks

#### 6.1 Integration

```
src/app/
├── pipeline.py     # Tích hợp Fall + Gesture
└── main.py        # CLI entry point

Chức năng:
  - Nhận input: file video hoặc webcam
  - Chạy Fall Detection và Hand Gesture song song
  - Merge kết quả và hiển thị
  - Log events qua Alert Manager
```

#### 6.2 CLI Interface

```bash
# Chạy với video file
python src/app/main.py --input video.mp4 --mode both

# Chạy với webcam
python src/app/main.py --input webcam --camera-id 0

# Chạy chỉ Fall Detection
python src/app/main.py --input video.mp4 --mode fall

# Chạy chỉ Hand Gesture
python src/app/main.py --input webcam --mode gesture
```

#### 6.3 Final Testing

```
Test scenarios:
  □ Video file: Fall events → phát alert
  □ Video file: Non-fall → không phát alert
  □ Webcam: Gesture recognition real-time
  □ Webcam: Người ngã → phát alert
  □ Camera disconnect → xử lý gracefully
  □ Invalid model path → error message rõ ràng
  □ CUDA unavailable → fallback CPU
```

#### 6.4 Documentation Finalization

```
docs/
├── UBUNTU_DEPLOYMENT.md    # Hướng dẫn deploy đầy đủ
└── MODEL_EVALUATION.md     # Báo cáo đánh giá tổng hợp

reports/
├── fall_detection/final_report.md
└── hand_gesture/final_report.md
```

### Acceptance Criteria

- [ ] Pipeline chạy end-to-end không crash
- [ ] Alert events được lưu đúng format JSON/CSV
- [ ] Performance: ≥ 10 FPS trên GPU
- [ ] README có hướng dẫn chạy đầy đủ và chính xác
- [ ] Toàn bộ docs đã được review

---

## RISK REGISTER – Các rủi ro kỹ thuật

| # | Rủi ro | Khả năng | Mức độ ảnh hưởng | Giải pháp |
|---|--------|---------|----------------|-----------|
| R1 | VRAM 4GB không đủ cho YOLO model lớn | Thấp | Trung bình | Dùng yolo11n-pose (nano) trước |
| R2 | Dependency conflict giữa packages | Trung bình | Cao | Dùng virtual environment riêng biệt |
| R3 | Dataset fall không đủ chất lượng | Trung bình | Rất cao | Tìm nhiều nguồn, kiểm tra kỹ trước train |
| R4 | Data leakage trong dataset split | Thấp | Rất cao | Chia theo video/subject, không ngẫu nhiên frame |
| R5 | False positive cao (người ngồi → Fall) | Cao | Cao | State Machine + dwell time + geometric check |
| R6 | Missed fall (False negative) | Trung bình | Rất cao | Ưu tiên Recall, điều chỉnh threshold |
| R7 | Camera viewpoint khác với training data | Cao | Cao | Thu thập data nhiều góc, augmentation |
| R8 | Tracking ID reset khi mất detection | Trung bình | Trung bình | Xử lý track loss trong State Machine |
| R9 | AGPL-3.0 restriction nếu commercial | Thấp | Cao | Đánh giá sớm, xem xét thay thế nếu cần |
| R10 | Ubuntu VM không có GPU phù hợp | Thấp | Cao | Chờ xác nhận cấu hình VM |
| R11 | MediaPipe không tương thích Python | Thấp | Trung bình | Kiểm tra version trước khi cài |
| R12 | Python 3.10 vs 3.13 conflict | Trung bình | Trung bình | Xác định rõ interpreter, dùng venv |
| R13 | Model performance quá chậm trên CPU | Trung bình | Cao | Test với CUDA, optimize model size |
| R14 | Ultralytics 8.0.26 không hỗ trợ YOLO11 | Trung bình | Trung bình | Cập nhật ultralytics trong venv |

---

*Cập nhật: 2026-11-30 | Phase: 1 – Planning*
