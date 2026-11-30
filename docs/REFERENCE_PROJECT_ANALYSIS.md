# docs/REFERENCE_PROJECT_ANALYSIS.md
# Phân tích 5 Repository Tham khảo

> Tài liệu này ghi lại kết quả nghiên cứu 5 repository tham khảo cho dự án.
> **Quan trọng**: Không copy code trực tiếp. Chỉ học hỏi kiến trúc, kỹ thuật và cách tiếp cận.

---

## Bảng tổng quan nhanh

| # | Repository | Nhóm | Kiến trúc chính | License | Áp dụng được |
|---|-----------|------|----------------|---------|-------------|
| 1 | udayraj28/fall-detection-vision | Fall Detection | YOLO11 + BoT-SORT + LSTM | Chưa rõ | Tham khảo kiến trúc |
| 2 | mfarchan-arm/Fall-Detection | Fall Detection | YOLO Pose + State Machine | Chưa rõ | Tham khảo logic |
| 3 | Ali-Daher1/fall-detection | Fall Detection | OpenPose + Random Forest | Chưa rõ | Baseline ML |
| 4 | Laidwin/GestureFlow | Hand Gesture | MediaPipe + Random Forest | MIT | Học ý tưởng feature engineering |
| 5 | harshxmarvel/HandGestureRecognition | Hand Gesture | MediaPipe + MLP | MIT | So sánh RF vs MLP |

---

## REFERENCE 1: udayraj28/fall-detection-vision

**URL**: https://github.com/udayraj28/fall-detection-vision

### Kiến trúc (Architecture)

```
Video Input
    ↓
YOLO11-Pose (pretrained, Ultralytics)
    ↓
17 Body Keypoints × N frames
    ↓
BoT-SORT Tracker → Persistent Track IDs
    ↓
Feature Extraction (30-frame window):
  - Body posture angle (góc nghiêng cơ thể)
  - Bounding box aspect ratio (tỷ lệ chiều cao/rộng)
  - Vertical velocity (tốc độ di chuyển theo chiều dọc)
  - Center of gravity drop (độ sụt trọng tâm)
    ↓
LSTM Classifier (input: 30 frames × features)
    ↓
Geometric Scorer (rule-based verification)
    ↓
Evidence Fusion
    ↓
State Machine → Alert
```

### Model

| Thành phần | Model | Ghi chú |
|-----------|-------|---------|
| Pose Estimation | YOLO11-Pose (n/s/m variants) | Ultralytics pretrained |
| Tracking | BoT-SORT | Built into Ultralytics |
| Classifier | LSTM (PyTorch) | Train riêng |

### Dataset

- Dự án mô tả dùng Fall Detection datasets chuẩn
- Cụ thể dataset chưa được xác nhận từ README
- Tạo sequences 30 frames từ video

### Training

1. Chạy YOLO Pose inference trên video dataset
2. Lưu keypoints theo track_id
3. Tạo sequences 30 frames
4. Train LSTM bằng PyTorch
5. Save model checkpoint

### Inference

1. YOLO Pose real-time
2. Track person
3. Buffer 30 frames
4. LSTM predict
5. Geometric score verification
6. State machine decision

### Metrics được đề cập

- Accuracy, Precision, Recall (theo README)
- Chưa có con số cụ thể được xác minh độc lập

### License

- **Chưa tìm thấy LICENSE file rõ ràng**
- README ghi mục đích giáo dục và nghiên cứu
- **Quyết định**: Chỉ dùng làm tài liệu tham khảo kiến trúc, KHÔNG copy code

### Những gì học được

| Kỹ thuật | Áp dụng vào dự án |
|---------|------------------|
| YOLO11-Pose + BoT-SORT | Pipeline tham khảo cho detection + tracking |
| 30-frame sliding window | Áp dụng concept này cho temporal analysis |
| Feature set (angle, velocity, aspect ratio) | Học danh sách features quan trọng |
| LSTM cho temporal classification | Mục tiêu dài hạn sau khi có baseline |
| Geometric scorer kết hợp LSTM | Fusion approach để giảm false positive |

### Những gì không phù hợp / cần cẩn thận

- License không rõ ràng → không được tái sử dụng code
- Chưa xác minh được performance metrics thực tế
- Ultralytics 8.0.26 đã cài có thể không tương thích với YOLO11 (cần phiên bản 8.1+)

---

## REFERENCE 2: mfarchan-arm/Fall-Detection

**URL**: https://github.com/mfarchan-arm/Fall-Detection

### Kiến trúc (Architecture)

```
Video Input
    ↓
YOLO Pose (YOLOv8/v11-Pose)
    ↓
17 Body Keypoints
    ↓
Human Tracking (ByteTrack hoặc tương tự)
    ↓
Kinematic Feature Extraction:
  - Torso Angle (góc nghiêng thân người)
  - Vertical Descent Rate (tốc độ hạ theo chiều dọc)
  - Angular Collapse Rate (tốc độ góc nghiêng thay đổi)
  - Landing Posture (tư thế khi chạm đất)
  - Bounding box aspect ratio
    ↓
Multi-State Kinematic State Machine:
  STANDING → TRANSITION → FALLEN
              ↓                ↓
          RECOVERING       (Alert)
    ↓
Alert với Cooldown
```

### Model

| Thành phần | Model | Ghi chú |
|-----------|-------|---------|
| Pose Estimation | YOLO Pose | Pretrained |
| Tracking | Tích hợp trong pipeline | — |
| Classification | Kinematic rules (không phải ML) | Rule-based |

### Điểm đặc biệt: State Machine

```
State: STANDING
  Điều kiện vào: torso_angle < 30°, aspect_ratio < 1.2, velocity ổn định
  
  → Nếu velocity đột ngột tăng DOWN, torso_angle tăng nhanh
  → Chuyển sang: TRANSITION

State: TRANSITION  
  Thời gian tối đa: ~1-2 giây
  
  → Nếu phục hồi (đứng lại): → STANDING
  → Nếu chạm đất và bất động: → FALLEN

State: FALLEN
  Điều kiện: torso_angle > 60°, aspect_ratio > 1.5, velocity ≈ 0
  Dwell time: Phải duy trì > N giây mới xác nhận
  
  → Trigger Alert
  → Chuyển sang: RECOVERING nếu có chuyển động

State: RECOVERING
  → Nếu về tư thế đứng: → STANDING
```

### Giải thích các Kinematic Features

| Feature | Công thức | Ý nghĩa |
|---------|-----------|---------|
| **Torso Angle** | arctan(Δy_spine / Δx_spine) | Góc nghiêng cơ thể. Đứng = ~0°, nằm = ~90° |
| **Vertical Descent Rate** | (hip_y[t] - hip_y[t-1]) / fps | Tốc độ hạ của hông. Âm = rơi xuống |
| **Angular Collapse Rate** | (angle[t] - angle[t-1]) / fps | Tốc độ thay đổi góc. Cao = đang ngã |
| **Aspect Ratio** | bbox_width / bbox_height | < 1 = đứng, > 1 = nằm |
| **Landing Posture** | torso_angle + velocity ≈ 0 | Tư thế bất động sau khi chạm đất |

### License

- **Không tìm thấy LICENSE file**
- **Quyết định**: Chỉ dùng làm tài liệu tham khảo thiết kế

### Những gì học được

| Kỹ thuật | Áp dụng vào dự án |
|---------|------------------|
| Kinematic features (torso angle, descent rate) | Đây là core features cần implement |
| Multi-state FSM với dwell time | Áp dụng ngay trong State Machine |
| Phân biệt Fall vs Sitting/Bending | Học cách định nghĩa threshold |
| Cooldown mechanism | Áp dụng trong Alert Manager |

### Những gì không phù hợp

- Hoàn toàn rule-based → không generalize tốt với các camera góc khác nhau
- Cần kết hợp với ML classifier để robust hơn
- Không có training component → khó adapt

---

## REFERENCE 3: Ali-Daher1/fall-detection

**URL**: https://github.com/Ali-Daher1/fall-detection

### Kiến trúc (Architecture)

```
Video Input
    ↓
OpenPose (body keypoint extraction)
hoặc YOLOv9 Pose (thử nghiệm)
    ↓
18/17 Body Keypoints
    ↓
Feature Engineering per frame:
  - Relative joint positions
  - Joint angles
  - Body inclination
  - Missing joint handling
    ↓
Feature Vector (per-frame)
    ↓
Random Forest Classifier
(hoặc các ML algorithm khác)
    ↓
Per-frame Classification:
  NORMAL / FALLING / FALLEN
```

### Điểm quan trọng cần lưu ý

> ⚠️ **Đây là Frame-level Classification** – phân loại từng frame độc lập.
> Không phải Temporal Classification như Reference 1 (chuỗi 30 frames).
> Điều này có nghĩa là: nếu ai đó nằm ngủ → model có thể classify là FALLEN.
> **Cần kết hợp với State Machine hoặc Temporal Analysis để giảm false positive.**

### Training Pipeline

```python
# Pseudo-code của approach
keypoints = openpose.extract(frame)         # 18 keypoints
features = engineer_features(keypoints)     # angles, distances, ratios
X.append(features)
y.append(label)                             # NORMAL / FALLING / FALLEN

# Train
rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train, y_train)

# Evaluate
print(classification_report(y_test, rf.predict(X_test)))
```

### Model

| Thành phần | Model | Ghi chú |
|-----------|-------|---------|
| Pose Estimation | OpenPose | Khó cài, cần build từ source |
| Thử nghiệm | YOLOv9 Pose | Thực tế hơn |
| Classifier | Random Forest | scikit-learn |

### License

- **Chưa xác nhận LICENSE**
- **Quyết định**: Chỉ dùng làm tài liệu tham khảo kỹ thuật

### Những gì học được

| Kỹ thuật | Áp dụng vào dự án |
|---------|------------------|
| Xây dựng dataset từ keypoints | Áp dụng pipeline tạo CSV features |
| Xử lý missing joints | Cần implement missing joint handling |
| Random Forest baseline | Dùng RF làm baseline đầu tiên |
| Feature engineering ideas | Học danh sách features từ keypoints |

### Những gì không phù hợp

- OpenPose: khó cài, chậm, ít maintained → Dùng YOLO Pose thay thế
- Frame-level classification không đủ → Cần temporal analysis
- Cần kết hợp với State Machine

---

## REFERENCE 4: Laidwin/GestureFlow

**URL**: https://github.com/Laidwin/GestureFlow

**License**: **MIT** (theo repository – thuận lợi)

### Kiến trúc (Architecture)

```
Webcam / Video
    ↓
MediaPipe Hands
    ↓
21 Hand Landmarks (x, y, z)
    ↓
Landmark Normalization:
  - Dịch chuyển gốc về wrist (điểm 0)
  - Normalize theo reference bone length
  - Loại bỏ scale và position dependency
    ↓
Feature Engineering (78 features):
  - 21 × 2 = 42 normalized (x, y) coordinates
  - Pairwise distances giữa các fingertip
  - Angles giữa các ngón tay
  - Palm orientation
    ↓
Random Forest Classifier
    ↓
Gesture Prediction + Confidence
```

### Feature Engineering chi tiết (78 features)

```
Group 1: Normalized landmark positions (42 features)
  - 21 landmarks × (x, y) = 42 values
  - Đã normalize về wrist origin
  - Đã scale theo palm size

Group 2: Fingertip-to-fingertip distances (10 features)
  - Distances: thumb-index, thumb-middle, thumb-ring, thumb-pinky
  - index-middle, index-ring, index-pinky
  - middle-ring, middle-pinky, ring-pinky

Group 3: Finger joint angles (10 features)
  - Góc uốn của từng ngón (MCP-PIP-DIP angle)
  - Thumb: 2 angles
  - Index, Middle, Ring, Pinky: 2 angles each

Group 4: Other geometric features (16 features)
  - Palm aspect ratio
  - Finger extension ratios
  - Various cross-finger angles
```

### Training

```python
# Data collection: webcam capture → save CSV
# columns: landmark_0_x, landmark_0_y, ..., landmark_20_z, label

# Train
rf = RandomForestClassifier(n_estimators=100, max_depth=10)
rf.fit(X_train, y_train)

# Save
joblib.dump(rf, 'gesture_rf_model.pkl')
```

### Dataset

- 4 người thu thập (hạn chế về diversity)
- Tập trung tay phải
- Yêu cầu Python 3.12+

### Hạn chế cần lưu ý

| Hạn chế | Giải pháp trong dự án của chúng ta |
|---------|-----------------------------------|
| Chỉ 4 người → thiếu diversity | Thu thập data từ nhiều người hơn |
| Chủ yếu tay phải | Thu thập cả hai tay |
| Chưa test cross-subject | Chia data theo subject_id |
| Python 3.12+ required | Kiểm tra tương thích với Python 3.10 |

### License: MIT ✅

Cho phép:
- Sử dụng, sao chép, sửa đổi
- Phân phối
- Sử dụng thương mại

Yêu cầu:
- Giữ nguyên copyright notice

### Những gì học được

| Kỹ thuật | Áp dụng vào dự án |
|---------|------------------|
| **78-feature engineering approach** | Điểm xuất phát tốt cho feature design |
| Normalize về wrist + scale | Core normalization technique |
| Pairwise distances + angles | Features bổ sung cho classification |
| Webcam data collection workflow | Tham khảo cho collect_gesture_data.py |

---

## REFERENCE 5: harshxmarvel/HandGestureRecognition

**URL**: https://github.com/harshxmarvel/HandGestureRecognition

**License**: **MIT** (theo repository)

### Kiến trúc (Architecture)

```
Webcam / Video
    ↓
MediaPipe Tasks API (Hand Landmarker)
    ↓
21 Landmarks × 3D (x, y, z)
    ↓
Landmark Normalization:
  - Normalize theo bounding box của hand
  - Center về wrist
    ↓
Feature Vector: 63 dimensions
  = 21 landmarks × (x, y, z)
    ↓
MLP Classifier (Multi-Layer Perceptron):
  - scikit-learn MLPClassifier
  - Hidden layers: (256, 128, 64)
  - Activation: ReLU
  - Solver: adam
    ↓
Gesture Prediction + Confidence
    ↓
Temporal Smoothing (vote qua N frames)
```

### Feature Vector: 63 dimensions

```
Feature vector = [
  landmark_0.x, landmark_0.y, landmark_0.z,   # Wrist
  landmark_1.x, landmark_1.y, landmark_1.z,   # Thumb CMC
  ...
  landmark_20.x, landmark_20.y, landmark_20.z  # Pinky Tip
]
# Total: 21 × 3 = 63 features
```

### MLP vs Random Forest

| Tiêu chí | MLP | Random Forest |
|---------|-----|---------------|
| Accuracy (nhỏ) | Có thể overfitting | Ổn định hơn |
| Accuracy (lớn) | Tốt hơn | Plateau |
| Training time | Lâu hơn | Nhanh |
| Interpretability | Khó | Dễ hơn (feature importance) |
| Hyperparameter tuning | Phức tạp | Đơn giản hơn |

### Unit Tests

Điểm nổi bật của repository này: có **unit tests cho landmark normalization**
```python
def test_normalize_landmarks():
    # Kiểm tra sau normalize, wrist phải ở gốc (0,0,0)
    # Kiểm tra scale invariance
    # Kiểm tra position invariance
```

### License: MIT ✅

### Những gì học được

| Kỹ thuật | Áp dụng vào dự án |
|---------|------------------|
| MLP Classifier setup | Dùng để so sánh với Random Forest |
| 63-feature baseline | So sánh với 78-feature approach |
| Temporal smoothing (voting) | Giảm flickering trong real-time |
| Unit test cho normalization | Áp dụng ngay trong tests/ |
| MediaPipe Tasks API | API mới nhất của MediaPipe |

---

## Tổng kết so sánh

### Fall Detection References

| Khía cạnh | Ref 1 (LSTM) | Ref 2 (State Machine) | Ref 3 (RF Baseline) |
|---------|-------------|----------------------|---------------------|
| Temporal Analysis | ✅ LSTM (30 frames) | ✅ FSM | ❌ Frame-level |
| False Positive Control | ✅ Geometric scorer | ✅ Dwell time | ❌ Yếu |
| Complexity | Cao | Trung bình | Thấp |
| Training cần | ✅ LSTM | ❌ Rules only | ✅ RF |
| Áp dụng được | Kiến trúc tham khảo | Logic + FSM | Baseline |

### Hand Gesture References

| Khía cạnh | Ref 4 (RF + 78) | Ref 5 (MLP + 63) |
|---------|----------------|-----------------|
| Features | 78 (richer) | 63 (simpler) |
| Classifier | Random Forest | MLP |
| License | MIT ✅ | MIT ✅ |
| Data diversity | Thấp (4 người) | Chưa rõ |
| Unit tests | ❌ | ✅ |

### Khuyến nghị cho dự án

**Fall Detection:**
- Lấy FSM logic từ Ref 2 (rõ ràng, dễ hiểu)
- Lấy feature set từ Ref 1 + Ref 2 (kinematic features)
- Dùng RF baseline từ Ref 3 concept (nhưng code riêng)
- Hướng đến LSTM như Ref 1 khi có dataset đủ lớn

**Hand Gesture:**
- Bắt đầu với feature approach của Ref 4 (richer features)
- So sánh RF vs MLP như Ref 5
- Lấy concept unit test từ Ref 5

---

*Cập nhật: 2026-11-30 | Nghiên cứu từ: Web research + README analysis*
*Lưu ý: Chưa clone và chạy code. Phân tích dựa trên README và web research.*
