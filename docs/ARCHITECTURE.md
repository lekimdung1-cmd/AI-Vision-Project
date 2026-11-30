# docs/ARCHITECTURE.md
# Kiến trúc hệ thống – AI Vision System

> Tài liệu này mô tả kiến trúc tổng thể, pipeline xử lý và các thành phần của hệ thống.

---

## 1. Kiến trúc tổng quan (High-Level Architecture)

```
┌─────────────────────────────────────────────────────────────┐
│                    AI Vision System                          │
│                                                             │
│  ┌──────────────┐    ┌─────────────────────────────────┐   │
│  │  Video Input  │    │        Alert Manager             │   │
│  │  (Adapter)    │    │  - Event logging                 │   │
│  │               │    │  - Cooldown management           │   │
│  │  - File       │    │  - JSON/CSV export               │   │
│  │  - Webcam     │    └────────────┬────────────────────┘   │
│  │  - RTSP(fut.) │                 │ receives events         │
│  └──────┬────────┘                 │                         │
│         │ frames                   │                         │
│         ▼                          │                         │
│  ┌──────────────┐         ┌────────┴────────┐               │
│  │Frame Processor│         │  Pipeline       │               │
│  │ - Resize      │         │  Coordinator    │               │
│  │ - Normalize   │─frames─→│  - Route frames │               │
│  │ - BGR→RGB     │         │  - Merge results│               │
│  └──────────────┘         └────────┬────────┘               │
│                                    │                         │
│              ┌─────────────────────┤                         │
│              │                     │                         │
│              ▼                     ▼                         │
│  ┌──────────────────┐   ┌──────────────────┐               │
│  │ FALL DETECTION   │   │ HAND GESTURE     │               │
│  │ PIPELINE         │   │ PIPELINE         │               │
│  │                  │   │                  │               │
│  │ YOLO Pose        │   │ MediaPipe Hands  │               │
│  │ Person Tracker   │   │ Normalizer       │               │
│  │ Feature Extract  │   │ Feature Extract  │               │
│  │ Geometric Score  │   │ Gesture Classify │               │
│  │ State Machine    │   │ Temporal Smooth  │               │
│  └──────────────────┘   └──────────────────┘               │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. MODULE A – Fall Detection Pipeline

### 2.1 Pipeline Flow

```
Video Frame
    │
    ▼
[1] YOLO Pose Estimator
    Input:  BGR frame (H×W×3)
    Output: List[Person]
            Person {
              track_id: int,
              bbox: [x1,y1,x2,y2],
              keypoints: ndarray(17×3),  # x, y, confidence
              confidence: float
            }
    │
    ▼
[2] Person Tracker (BoT-SORT)
    Input:  Detections from YOLO
    Output: Same but with stable track_ids across frames
    Purpose: Mỗi người có ID nhất quán qua các frames
    │
    ▼
[3] Keypoint Buffer (per track_id)
    Input:  keypoints + track_id
    Output: Deque[30 frames] of keypoints
    Purpose: Lưu lịch sử 30 frames để phân tích chuỗi thời gian
    │
    ▼
[4] Feature Extractor
    Input:  Buffer 30 frames keypoints
    Output: Feature vector
    Features:
      - torso_angle: float          # Góc nghiêng cơ thể (độ)
      - aspect_ratio: float         # bbox W/H ratio
      - vertical_velocity: float    # Tốc độ dịch chuyển dọc
      - angular_velocity: float     # Tốc độ thay đổi góc nghiêng
      - hip_height: float           # Vị trí hông (normalized)
      - body_orientation: float     # Hướng cơ thể
      - motion_magnitude: float     # Độ lớn chuyển động tổng
      - temporal_variation: float   # Độ biến đổi qua nhiều frames
    │
    ├─── [5a] Geometric Scorer ──────────────────────────────┐
    │         Input: single-frame features                    │
    │         Output: geometric_score (0.0-1.0)              │
    │         Logic:                                          │
    │           - torso_angle > 60° → +0.3                   │
    │           - aspect_ratio > 1.5 → +0.3                  │
    │           - hip_height < 0.3 → +0.2                    │
    │           - vertical_velocity > threshold → +0.2       │
    │                                                         │
    └─── [5b] Fall Classifier ───────────────────────────────┤
              Input: temporal feature sequence               │
              Phase 1: Rule-based baseline                    │
              Phase 2: Random Forest (trained)               │
              Phase 3: LSTM (khi có dataset)                 │
              Output: fall_probability (0.0-1.0)             │
                       fall_class: NORMAL|FALLING|FALLEN     │
                                                             │
    ◄────────────────────────────────────────────────────────┘
    │
    ▼
[6] Evidence Fusion
    Input:  geometric_score + fall_probability
    Formula: fused_score = w1 * geometric + w2 * ml_score
    Output: fused_evidence (0.0-1.0)
    │
    ▼
[7] State Machine (Finite State Machine)
    States: NORMAL → POSSIBLE_FALL → FALL_CONFIRMED → RECOVERING
    
    Transitions:
    NORMAL:
      fused_evidence > 0.5 for 3+ frames → POSSIBLE_FALL
    
    POSSIBLE_FALL:
      fused_evidence > 0.7 AND duration > 1.0s → FALL_CONFIRMED
      fused_evidence < 0.3 → NORMAL (false alarm)
    
    FALL_CONFIRMED:
      Trigger Alert
      person moves significantly → RECOVERING
    
    RECOVERING:
      posture returns to normal → NORMAL
    │
    ▼
[8] Alert Trigger (nếu FALL_CONFIRMED)
    → Alert Manager
```

### 2.2 Giải thích 17 Body Keypoints (COCO Format)

```
Keypoint Index → Tên khớp:
  0  → Nose (Mũi)
  1  → Left Eye (Mắt trái)
  2  → Right Eye (Mắt phải)
  3  → Left Ear (Tai trái)
  4  → Right Ear (Tai phải)
  5  → Left Shoulder (Vai trái)
  6  → Right Shoulder (Vai phải)
  7  → Left Elbow (Khuỷu tay trái)
  8  → Right Elbow (Khuỷu tay phải)
  9  → Left Wrist (Cổ tay trái)
  10 → Right Wrist (Cổ tay phải)
  11 → Left Hip (Hông trái)
  12 → Right Hip (Hông phải)
  13 → Left Knee (Đầu gối trái)
  14 → Right Knee (Đầu gối phải)
  15 → Left Ankle (Mắt cá chân trái)
  16 → Right Ankle (Mắt cá chân phải)

Các keypoint quan trọng nhất cho Fall Detection:
  - Vai (5, 6) + Hông (11, 12) → Torso Angle
  - Hông (11, 12) → Hip Height, Vertical Velocity
  - Toàn bộ → Bounding Box Aspect Ratio
  - Mũi (0) → Head Position
```

### 2.3 Tính toán Torso Angle

```
Torso Vector = midpoint(shoulders) → midpoint(hips)

shoulder_mid = (keypoints[5] + keypoints[6]) / 2
hip_mid = (keypoints[11] + keypoints[12]) / 2

dx = hip_mid.x - shoulder_mid.x
dy = hip_mid.y - shoulder_mid.y

torso_angle = abs(arctan2(dx, dy)) * 180 / π

Giải thích:
  torso_angle ≈ 0°   → Người đứng thẳng
  torso_angle ≈ 45°  → Người đang cúi hoặc chuyển tiếp
  torso_angle ≈ 90°  → Người nằm ngang (Fall candidate)
```

### 2.4 State Machine Chi tiết

```
                    ┌──────────┐
           ┌────────│  NORMAL  │◄──────────────────┐
           │        └──────────┘                   │
           │             │                          │
           │   fused_score > 0.5                   │
           │   for 3+ consecutive frames           │ recovered_posture
           │             │                          │
           │             ▼                          │
           │      ┌──────────────┐                 │
           │      │POSSIBLE_FALL │                 │
           │      └──────────────┘                 │
           │          │        │                   │
           │  score<0.3│        │score>0.7          │
           │  recovery │        │duration>1s        │
           │           ▼        ▼                   │
           │      NORMAL   ┌──────────────┐        │
           │               │FALL_CONFIRMED│        │
           │               └──────────────┘        │
           │                      │                 │
           │               [ALERT FIRED]            │
           │                      │                 │
           │               person moves             │
           │                      ▼                 │
           │               ┌──────────┐            │
           └───────────────│RECOVERING│────────────┘
                           └──────────┘
```

---

## 3. MODULE B – Hand Gesture Pipeline

### 3.1 Pipeline Flow

```
Video Frame
    │
    ▼
[1] MediaPipe Hand Landmarker
    Input:  RGB frame
    Output: List[HandResult]
            HandResult {
              landmarks: List[21 × (x,y,z)],
              handedness: "Left" | "Right",
              hand_score: float
            }
    │
    ▼
[2] Landmark Normalizer
    Input:  21 raw landmarks (normalized image coords)
    Steps:
      a. Translate: subtract wrist position → wrist = (0,0,0)
      b. Scale: divide by reference bone length (wrist→middle_mcp)
      c. Result: scale & position independent features
    Output: 21 normalized landmarks
    │
    ▼
[3] Feature Extractor
    Input:  21 normalized landmarks
    Output: Feature vector (~78 dimensions)
    
    Feature Groups:
      Group A: Normalized positions (42 features)
        → 21 × (x, y) = 42
      
      Group B: Pairwise fingertip distances (10 features)
        → thumb↔index, thumb↔middle, thumb↔ring, thumb↔pinky
        → index↔middle, index↔ring, index↔pinky
        → middle↔ring, middle↔pinky, ring↔pinky
      
      Group C: Finger bend angles (15 features)
        → Mỗi ngón 3 joints → 2 angles × 5 ngón = 10 angles
        → Thêm 5 angle giữa các ngón
      
      Group D: Palm features (11 features)
        → Palm width/height ratio
        → Thumb opposition angle
        → Finger spread angles
        → ...
    │
    ▼
[4] Gesture Classifier
    Phase 1: Random Forest (scikit-learn)
    Phase 2: MLP Classifier (scikit-learn)
    
    Input:  Feature vector (~78 dim)
    Output: 
      predicted_class: str (OPEN_PALM|FIST|THUMBS_UP|...)
      confidence: float (0.0-1.0)
      class_probabilities: dict
    
    UNKNOWN handling:
      if max(probabilities) < UNKNOWN_THRESHOLD:
        predicted_class = "UNKNOWN"
    │
    ▼
[5] Temporal Smoother
    Input:  Sequence of N recent predictions
    Method: Majority voting hoặc probability averaging
    Window: 5-10 frames
    Output: Smoothed prediction (giảm flickering)
    
    Giải thích: Nếu trong 5 frames gần nhất:
      3× THUMBS_UP, 1× OPEN_PALM, 1× UNKNOWN
      → Output: THUMBS_UP
    │
    ▼
[6] Result
    - gesture_label: str
    - confidence: float
    - smoothed: bool
    → Hiển thị trên frame
    → Gửi đến Alert Manager nếu cần
```

### 3.2 Giải thích 21 Hand Landmarks

```
MediaPipe Hand Landmarks:
  
  0  → WRIST (Cổ tay)
  
  Ngón cái (Thumb):
  1  → THUMB_CMC   (carpometacarpal – khớp gốc)
  2  → THUMB_MCP   (metacarpophalangeal – đốt 1)
  3  → THUMB_IP    (interphalangeal – đốt 2)
  4  → THUMB_TIP   (đầu ngón)
  
  Ngón trỏ (Index):
  5  → INDEX_MCP
  6  → INDEX_PIP
  7  → INDEX_DIP
  8  → INDEX_TIP
  
  Ngón giữa (Middle):
  9  → MIDDLE_MCP
  10 → MIDDLE_PIP
  11 → MIDDLE_DIP
  12 → MIDDLE_TIP
  
  Ngón áp út (Ring):
  13 → RING_MCP
  14 → RING_PIP
  15 → RING_DIP
  16 → RING_TIP
  
  Ngón út (Pinky):
  17 → PINKY_MCP
  18 → PINKY_PIP
  19 → PINKY_DIP
  20 → PINKY_TIP

Viết tắt:
  CMC = Carpometacarpal (khớp giữa cổ tay và bàn tay)
  MCP = Metacarpophalangeal (khớp đốt 1 ngón tay)
  PIP = Proximal Interphalangeal (khớp đốt 2 ngón tay)
  DIP = Distal Interphalangeal (khớp đốt 3 ngón tay)
  TIP = Đầu ngón tay
```

### 3.3 Gesture Definitions (Định nghĩa cử chỉ)

| Gesture | Landmarks đặc trưng | Điều kiện nhận diện |
|---------|-------------------|-------------------|
| **OPEN_PALM** | Tất cả fingertips | Tất cả ngón duỗi thẳng |
| **FIST** | Tất cả fingertips | Tất cả ngón gập vào lòng bàn tay |
| **THUMBS_UP** | Thumb TIP + others | Thumb TIP cao nhất, 4 ngón còn lại gập |
| **POINTING** | Index TIP + others | Index duỗi thẳng, 4 ngón còn lại gập |
| **OK_SIGN** | Thumb + Index tips | Thumb TIP và Index TIP chạm/gần nhau; Middle, Ring, Pinky duỗi |
| **UNKNOWN** | — | Confidence < threshold |

---

## 4. MODULE C – Alert System

### 4.1 Alert Event Schema

```python
{
  "event_id": "uuid4-string",
  "event_type": "FALL_CONFIRMED" | "GESTURE_DETECTED" | "FALL_POSSIBLE",
  "timestamp": "2026-11-30T08:00:00+07:00",    # ISO 8601
  "camera_id": "CAM_001",                        # Từ config
  "person_id": "12",                             # track_id nếu có
  "confidence": 0.87,                            # 0.0 - 1.0
  "status": "NEW" | "ACKNOWLEDGED",
  "fall_state": "FALL_CONFIRMED",                # Chỉ cho fall events
  "gesture_label": null,                         # Chỉ cho gesture events
  "evidence_path": "outputs/events/ev_xxx.jpg",  # Nếu được phép
  "event_metadata": {
    "geometric_score": 0.75,
    "ml_score": 0.90,
    "fused_score": 0.87,
    "frame_number": 1234,
    "duration_seconds": 2.5,
    "keypoints_confidence": 0.92
  }
}
```

### 4.2 Cooldown & Deduplication

```
Cooldown Logic:
  - Mỗi (camera_id, person_id, event_type) có cooldown riêng
  - Default cooldown: 30 giây
  - Trong cooldown period: không phát alert mới
  - Cooldown reset khi person trở về NORMAL > 10 giây

Deduplication:
  - Dùng hash của (camera_id, person_id, event_type, time_window)
  - Time window: 60 giây
  - Không gửi duplicate events
```

---

## 5. File Structure Mapping

```
Thành phần trong architecture → File trong src/
─────────────────────────────────────────────────
Video Input Adapter          → src/camera/video_source.py
Frame Preprocessor           → src/camera/frame_processor.py
Pipeline Coordinator         → src/app/pipeline.py
Main Application             → src/app/main.py

YOLO Pose Estimator          → src/fall_detection/pose_estimator.py
Person Tracker               → src/fall_detection/person_tracker.py
Fall Feature Extractor       → src/fall_detection/feature_extractor.py
Geometric Scorer             → src/fall_detection/geometric_scorer.py
Fall Classifier              → src/fall_detection/fall_classifier.py
State Machine                → src/fall_detection/state_machine.py

MediaPipe Hand Landmarker    → src/hand_gesture/hand_landmarker.py
Landmark Normalizer          → src/hand_gesture/normalizer.py
Gesture Feature Extractor    → src/hand_gesture/feature_extractor.py
Gesture Classifier           → src/hand_gesture/gesture_classifier.py

Alert Manager                → src/alerts/alert_manager.py

Config loader                → src/common/config.py
Logger                       → src/common/logger.py
Utilities                    → src/common/utils.py
```

---

## 6. Data Flow Diagram

```
                FRAME t
                   │
    ┌──────────────┼──────────────┐
    │              │              │
    ▼              ▼              ▼
YOLO Pose    MediaPipe       (future)
Estimator    Hands
    │              │
    ▼              ▼
Keypoints    Landmarks
(17 × 3)     (21 × 3)
    │              │
    ▼              ▼
Tracker      Normalizer
    │              │
    ▼              ▼
Buffer       Feature
(30 frames)  Vector
    │              │
    ▼              ▼
Features     RF/MLP
Extractor    Classifier
    │              │
    ▼              ▼
Geometric    Gesture
Score        + Confidence
    │              │
    ▼              ▼
Evidence     Temporal
Fusion       Smoother
    │              │
    ▼              ▼
State        Gesture
Machine      Result
    │              │
    └──────┬───────┘
           │
           ▼
     Alert Manager
     Event Logger
```

---

## 7. Design Decisions & Trade-offs

| Quyết định | Lý do | Trade-off |
|-----------|-------|-----------|
| Dùng YOLO pretrained (không train) | VRAM 4GB giới hạn, pretrained đã tốt | Có thể miss some domain-specific cases |
| Bắt đầu với RF, không phải LSTM | Dataset chưa có, iteration nhanh hơn | Phải refactor sau khi có data |
| Temporal smoothing 5 frames | Giảm flickering | Delay nhỏ trong response |
| State Machine dwell time 1-2s | Giảm false positive | Miss fall nếu người ngã và đứng lại ngay |
| Evidence Fusion | Robust hơn | Phức tạp hơn single classifier |
| Cooldown 30s | Tránh spam alerts | Miss repeat events trong 30s |

---

*Cập nhật: 2026-11-30 | Phase: 1 – Architecture Design*
