# docs/DATASET_GUIDE.md
# Hướng dẫn Dataset – AI Vision System

> Tài liệu này mô tả chiến lược, nguồn dữ liệu, quy trình xử lý và các vấn đề
> đạo đức liên quan đến dataset của dự án.

---

## 1. TỔNG QUAN CHIẾN LƯỢC DỮ LIỆU

### Nguyên tắc quan trọng

> ⚠️ **Không tải dataset lớn khi chưa được người dùng xác nhận về license và dung lượng.**
>
> ⚠️ **Không chia dataset ngẫu nhiên từng frame** – phải chia theo video hoặc subject để tránh data leakage.
>
> ⚠️ **Không dùng kết quả test set để điều chỉnh model** – test set chỉ dùng lần cuối.

---

## 2. MODULE B – HAND GESTURE DATASET

### 2.1 Chiến lược thu thập

Chúng ta sẽ **tự thu thập dữ liệu** từ webcam bằng tool tự xây dựng.

**Lợi ích:**
- Hiểu rõ dữ liệu mình đang dùng
- Kiểm soát chất lượng và diversity
- Không cần lo về license phức tạp
- Học được quy trình data collection thực tế

**Lịch trình thu thập:**
```
Target per gesture: 100-200 mẫu × 5 gestures = 500-1000 mẫu tổng
Người thu thập: ≥ 3 người khác nhau (Subject A, B, C, ...)
Điều kiện: Nhiều ánh sáng, góc tay, khoảng cách, background
```

### 2.2 Danh sách Gestures

| Label | Tên | Mô tả | Note |
|-------|-----|-------|------|
| `OPEN_PALM` | Mở bàn tay | 5 ngón duỗi thẳng | Hướng bàn tay có thể thay đổi |
| `FIST` | Nắm bàn tay | 5 ngón gập vào trong | Chú ý thumb position |
| `THUMBS_UP` | Giơ ngón cái | Chỉ thumb duỗi, 4 ngón gập | Thumb pointing up |
| `POINTING` | Chỉ ngón trỏ | Chỉ index duỗi, còn lại gập | Hướng ngón có thể khác nhau |
| `OK_SIGN` | Ký hiệu OK | Thumb + Index tạo vòng tròn | Middle, Ring, Pinky duỗi |
| `UNKNOWN` | Không xác định | Các cử chỉ khác | Thu thập để train UNKNOWN class |

### 2.3 Cấu trúc lưu dữ liệu

```
datasets/hand_gesture/
├── raw/
│   ├── subject_A/
│   │   ├── session_001/
│   │   │   ├── OPEN_PALM_001.csv
│   │   │   ├── FIST_001.csv
│   │   │   └── ...
│   │   └── session_002/
│   └── subject_B/
│       └── session_001/
├── processed/
│   ├── all_data.csv           # Toàn bộ data sau feature extraction
│   ├── train.csv              # Train split
│   ├── val.csv                # Validation split
│   ├── test.csv               # Test split (KHÔNG ĐƯỢC NHÌN khi tuning model)
│   └── data_summary.json      # Thống kê số lượng mẫu
└── annotations/
    ├── metadata.json          # Subject info, session info
    ├── gesture_definitions.md # Định nghĩa chính xác từng gesture
    └── schema.json            # Schema của CSV files
```

### 2.4 Schema CSV file (raw data)

```csv
# File: raw/subject_A/session_001/OPEN_PALM_001.csv
# Mỗi dòng = 1 frame
frame_id,subject_id,session_id,gesture_label,handedness,
lm_0_x,lm_0_y,lm_0_z,
lm_1_x,lm_1_y,lm_1_z,
...
lm_20_x,lm_20_y,lm_20_z,
hand_score,
timestamp
```

### 2.5 Schema CSV file (processed/features)

```csv
# File: processed/train.csv  
# Mỗi dòng = 1 mẫu đã extract features
subject_id,session_id,gesture_label,
feat_norm_0_x, feat_norm_0_y,
...feat 42 normalized positions...,
feat_dist_thumb_index,
...feat 10 pairwise distances...,
feat_angle_thumb_mcp,
...feat 15 angles...,
feat_palm_ratio,
...feat 11 palm features...
```

### 2.6 Cách chia dữ liệu (Train/Val/Test Split)

```
Chia theo Subject – không phải frame!

Ví dụ:
  Subject A → Train
  Subject B → Train  
  Subject C → Validation
  Subject D → Test (nếu có đủ người)

Nếu chỉ có 3 người:
  Subject A, B → Train (60-70%)
  Subject C → Validation (20%)
  Test: Thu thập thêm từ Subject mới khi evaluate

Lý do chia theo Subject:
  - Nếu chia ngẫu nhiên từng frame:
    Subject A frame 100 → Train
    Subject A frame 101 → Test
    → Model đã "thấy" bàn tay của Subject A trong train
    → Test score sẽ cao giả tạo (data leakage!)
```

### 2.7 Data Quality Checklist

```
Trước khi training:
  □ Mỗi gesture có ≥ 100 mẫu
  □ Mỗi gesture có ≥ 2 subjects
  □ Kiểm tra class balance
  □ Kiểm tra hand_score distribution (loại bỏ mẫu confidence < 0.7)
  □ Kiểm tra duplicates
  □ Kiểm tra nan/inf trong features
  □ Visualize một số mẫu từ mỗi class
```

---

## 3. MODULE A – FALL DETECTION DATASET

### 3.1 Các nguồn dataset công khai

> ⚠️ **Phải đọc và hiểu license trước khi tải.** Liên hệ tác giả nếu không rõ.

#### Nguồn 1: GMDCSA-24

| Thông tin | Chi tiết |
|-----------|---------|
| Tên đầy đủ | GMDCSA24: A Dataset for Human Fall Detection in Videos |
| URL | https://zenodo.org/records/GMDCSA24 |
| Loại data | Video RGB (webcam) |
| Nội dung | 81 fall videos + 79 ADL videos |
| Môi trường | Home environments |
| Điều kiện | Day/Night, different lighting |
| Resolution | Low-resolution webcam |
| License | CC BY (Creative Commons Attribution) |
| Có thể dùng | ✅ Cho research và education |
| Cần trích dẫn | ✅ Dutta et al., Data in Brief, 2024 |
| Dung lượng ước tính | ~2-5 GB |

**Đánh giá GMDCSA-24:**
- ✅ License rõ ràng (CC BY)
- ✅ Mới (2024), phù hợp với camera góc hiện đại
- ✅ Có cả Fall và ADL (Activities of Daily Living)
- ⚠️ Chỉ 81 fall videos → có thể không đủ cho LSTM
- ⚠️ Low resolution → keypoint quality có thể thấp

#### Nguồn 2: Le2i Fall Dataset

| Thông tin | Chi tiết |
|-----------|---------|
| Tên đầy đủ | Le2i Fall Detection Dataset |
| URL | Kaggle hoặc university repo |
| Loại data | Video RGB |
| Nội dung | Multiple environments (home, office, coffee shop, classroom) |
| License | Research/educational use only |
| Có thể dùng | ⚠️ Chỉ cho nghiên cứu, không commercial |
| Cần trích dẫn | ✅ Le2i team papers |
| Dung lượng ước tính | ~3-8 GB |

#### Nguồn 3: UR Fall Detection Dataset

| Thông tin | Chi tiết |
|-----------|---------|
| Tên đầy đủ | University of Rzeszow Fall Detection Dataset |
| URL | fenix.ur.edu.pl |
| Loại data | RGB + Depth (Kinect) + Accelerometer |
| License | CC BY-NC-SA 4.0 (NonCommercial!) |
| Có thể dùng | ⚠️ Chỉ non-commercial research |
| Cần trích dẫn | ✅ Kwolek & Kepski, 2014 |
| Dung lượng ước tính | ~2-4 GB |

**⚠️ NC-SA = NonCommercial ShareAlike**: Không được dùng cho mục đích thương mại. Nếu publish project/model → phải ShareAlike.

#### Nguồn 4: Tự thu thập

Nếu không có dataset phù hợp, có thể tự thu thập:
- Quay video té ngã (có an toàn)
- Quay các hoạt động dễ nhầm: ngồi, cúi, nằm nghỉ
- Chú ý: Cần sự đồng ý của người xuất hiện trong video

### 3.2 Cấu trúc lưu Fall Dataset

```
datasets/fall_detection/
├── raw/
│   ├── gmdcsa24/              # Sau khi tải về và giải nén
│   │   ├── falls/
│   │   │   ├── video_001.mp4
│   │   │   └── ...
│   │   └── adl/
│   │       ├── video_001.mp4
│   │       └── ...
│   └── self_collected/        # Video tự thu thập
├── processed/
│   ├── keypoints/             # CSV với keypoints từ YOLO Pose
│   │   ├── video_001_keypoints.csv
│   │   └── ...
│   ├── sequences/             # Numpy arrays: (N, 30, features)
│   │   ├── train_sequences.npy
│   │   ├── train_labels.npy
│   │   ├── val_sequences.npy
│   │   ├── val_labels.npy
│   │   ├── test_sequences.npy
│   │   └── test_labels.npy
│   └── data_summary.json
└── annotations/
    ├── video_manifest.csv     # Danh sách video + label
    ├── temporal_annotations/  # Timestamps của fall events trong video
    └── README.md
```

### 3.3 Schema – Keypoint CSV

```csv
# File: processed/keypoints/video_001_keypoints.csv
frame_id,video_id,timestamp,track_id,
kp_nose_x,kp_nose_y,kp_nose_conf,
kp_left_eye_x,kp_left_eye_y,kp_left_eye_conf,
...
kp_right_ankle_x,kp_right_ankle_y,kp_right_ankle_conf,
bbox_x1,bbox_y1,bbox_x2,bbox_y2,
person_confidence,
frame_label,        # NORMAL, FALLING, FALLEN
sequence_label,     # Label cho sequence chứa frame này
split               # train, val, test
```

### 3.4 Labeling Strategy (Gán nhãn)

```
Frame-level labeling:
  NORMAL:  Không có sự kiện bất thường
  FALLING: Frame trong quá trình đang ngã
           (từ khi bắt đầu mất thăng bằng đến khi chạm đất)
  FALLEN:  Frame sau khi người đã nằm xuống
           (trong vòng T giây sau khi chạm đất)

Sequence-level labeling (cho LSTM):
  Một sequence 30 frames được label FALL nếu:
    - Chứa ≥ 1 frame FALLING
    - Hoặc chứa ≥ 1 frame FALLEN trong T giây kể từ FALLING

Khó khăn trong labeling:
  - Ranh giới giữa BENDING và FALLING
  - Người ngồi xuống từ từ vs. ngã từ từ
  - Camera angle ảnh hưởng đến visibility
```

### 3.5 Data Augmentation (Tăng cường dữ liệu)

Cho keypoint-based data:
```python
# Áp dụng cho training set, KHÔNG cho val/test

# 1. Horizontal flip (lật ngang)
#    Đổi Left/Right keypoints
#    keypoints_flipped = flip_keypoints_lr(keypoints)

# 2. Gaussian noise
#    Thêm noise nhỏ vào confidence cao
#    keypoints_noisy = keypoints + np.random.normal(0, 0.01, shape)

# 3. Speed augmentation (thay đổi tốc độ)
#    Resample sequence để simulate nhanh/chậm hơn
```

---

## 4. ĐẠO ĐỨC VÀ QUYỀN RIÊNG TƯ

### 4.1 Dữ liệu video có người

```
Khi tự thu thập video:
  ✅ Phải có sự đồng ý rõ ràng từ mọi người xuất hiện
  ✅ Thông báo mục đích sử dụng (research/education)
  ✅ Lưu trữ an toàn, không chia sẻ công khai
  ✅ Không gắn thông tin cá nhân vào dataset
  ✅ Có quyền rút lui khỏi dataset nếu muốn
  ❌ Không quay người mà không biết
  ❌ Không dùng cho mục đích khác ngoài đã thỏa thuận
```

### 4.2 Dataset công khai

```
  ✅ Đọc và hiểu license trước khi dùng
  ✅ Trích dẫn đúng nguồn trong báo cáo
  ✅ Tuân thủ điều kiện sử dụng (NC, SA, v.v.)
  ✅ Không tái phân phối dataset khi chưa được phép
  ✅ Lưu hồ sơ license trong LICENSES_AND_ATTRIBUTION.md
```

### 4.3 Lưu ý khi lưu evidence (hình ảnh cảnh báo)

```
Khi system lưu hình ảnh tại thời điểm fall:
  ✅ Có thể blur/mask khuôn mặt
  ✅ Lưu tại location bảo mật
  ✅ Không gửi lên cloud khi chưa được phép
  ✅ Có cơ chế xóa sau thời gian nhất định
  ✅ Thông báo cho người dùng về việc lưu evidence
```

---

## 5. KẾ HOẠCH TĂNG TRƯỞNG DỮ LIỆU

```
Giai đoạn 1 (MVP):
  Hand Gesture: 100-200 mẫu/gesture, 3 subjects
  Fall Detection: 1 dataset công khai có license phù hợp

Giai đoạn 2 (Cải thiện):
  Hand Gesture: 500+ mẫu/gesture, 5+ subjects
  Fall Detection: Bổ sung dataset thứ 2, tự thu thập thêm

Giai đoạn 3 (Production):
  Hand Gesture: 1000+ mẫu/gesture, 10+ subjects
  Fall Detection: Kết hợp 3+ dataset, nhiều environments
```

---

## 6. TOOL TỰ THU THẬP DỮ LIỆU

### 6.1 `scripts/collect_gesture_data.py`

```
Chức năng:
  - Mở webcam
  - Hiển thị countdown
  - Chụp N frames cho mỗi gesture
  - Lưu landmarks + features vào CSV
  - Cho phép xem preview và xóa mẫu xấu

Usage:
  python scripts/collect_gesture_data.py \
    --gesture OPEN_PALM \
    --subject subject_A \
    --samples 100 \
    --output datasets/hand_gesture/raw
```

### 6.2 `scripts/prepare_dataset.py`

```
Chức năng:
  - Đọc raw CSV files
  - Trích xuất features
  - Normalize
  - Chia train/val/test theo subject
  - Lưu processed CSV

Usage:
  python scripts/prepare_dataset.py \
    --module gesture \
    --input datasets/hand_gesture/raw \
    --output datasets/hand_gesture/processed
```

### 6.3 `scripts/extract_pose_dataset.py`

```
Chức năng:
  - Đọc video files
  - Chạy YOLO Pose
  - Extract keypoints
  - Apply temporal labels
  - Tạo sequences 30 frames
  - Lưu numpy arrays

Usage:
  python scripts/extract_pose_dataset.py \
    --input datasets/fall_detection/raw/gmdcsa24 \
    --output datasets/fall_detection/processed \
    --sequence-length 30
```

---

*Cập nhật: 2026-11-30 | Phase: 1 – Planning*
