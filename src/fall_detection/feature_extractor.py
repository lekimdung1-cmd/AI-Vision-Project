"""Trích xuất đặc trưng hình học và động học (kinematic features) cho Fall Detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence
import numpy as np


NUM_COCO_KEYPOINTS = 17
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_HIP = 11
RIGHT_HIP = 12


@dataclass(frozen=True)
class FallFeatures:
    """Tập đặc trưng trích xuất từ một frame của một người được theo dõi."""

    valid: bool
    torso_angle: float
    aspect_ratio: float
    hip_height_norm: float
    vertical_velocity: float
    angular_velocity: float
    motion_magnitude: float
    mean_confidence: float
    bbox_height_norm: float = 0.0
    torso_y_span: float = 0.0


class FallFeatureExtractor:
    """Tính toán các đặc trưng tư thế và chuyển động từ 17 COCO keypoints.

    Các đặc trưng chính:
    - `torso_angle`: Góc nghiêng thân người so với phương thẳng đứng (0° = đứng, 90° = nằm).
    - `aspect_ratio`: Tỷ lệ `width / height` của bounding box (> 1.0 khi nằm ngang).
    - `hip_height_norm`: Độ cao hông chuẩn hóa theo chiều cao frame (0 = sát đáy, 1 = đỉnh).
    - `vertical_velocity`: Vận tốc rơi theo trục y chuẩn hóa (dương = đi xuống).
    - `angular_velocity`: Tốc độ thay đổi góc thân người (độ/giây).
    - `motion_magnitude`: Độ lớn dịch chuyển trung bình của các khớp hợp lệ.
    """

    def __init__(self, min_keypoint_confidence: float = 0.3) -> None:
        self.min_keypoint_confidence = min_keypoint_confidence

    def _valid_midpoint(
        self, keypoints: np.ndarray, idx_a: int, idx_b: int
    ) -> tuple[bool, np.ndarray]:
        """Tính trung điểm hai khớp nếu ít nhất một khớp đạt ngưỡng tin cậy."""
        pts: list[np.ndarray] = []
        for idx in (idx_a, idx_b):
            if keypoints[idx, 2] >= self.min_keypoint_confidence:
                pts.append(keypoints[idx, :2])
        if not pts:
            return False, np.zeros(2, dtype=np.float32)
        return True, np.mean(pts, axis=0).astype(np.float32)

    def extract(
        self,
        keypoints: np.ndarray,
        bbox: Sequence[float],
        frame_shape: tuple[int, int],
        prev_features: FallFeatures | None = None,
        prev_keypoints: np.ndarray | None = None,
        prev_hip_y_norm: float | None = None,
        dt: float = 1.0 / 30.0,
    ) -> tuple[FallFeatures, float | None]:
        """Trích xuất `FallFeatures` từ 17 keypoints và bounding box.

        Args:
            keypoints: Mảng shape `(17, 3)` gồm `(x, y, confidence)`.
            bbox: `[x1, y1, x2, y2]` theo pixel.
            frame_shape: `(frame_height, frame_width)`.
            prev_features: Đặc trưng ở frame trước (để tính `angular_velocity`).
            prev_keypoints: Keypoints ở frame trước (để tính `motion_magnitude`).
            prev_hip_y_norm: Tọa độ y chuẩn hóa của hông ở frame trước.
            dt: Khoảng thời gian giữa 2 frame (giây).

        Returns:
            Tuple `(FallFeatures, current_hip_y_norm)`.
        """
        kp = np.asarray(keypoints, dtype=np.float32)
        if kp.shape != (NUM_COCO_KEYPOINTS, 3) or not np.all(np.isfinite(kp)):
            raise ValueError(f"Keypoints phải có shape (17, 3) hữu hạn, nhận được {kp.shape}")

        frame_h, frame_w = frame_shape
        if frame_h <= 0 or frame_w <= 0:
            raise ValueError(f"Kích thước frame không hợp lệ: {frame_shape}")

        x1, y1, x2, y2 = [float(v) for v in bbox]
        box_w = max(x2 - x1, 1.0)
        box_h = max(y2 - y1, 1.0)
        aspect_ratio = box_w / box_h

        valid_mask = kp[:, 2] >= self.min_keypoint_confidence
        mean_conf = float(np.mean(kp[:, 2]))

        has_shoulder, shoulder_mid = self._valid_midpoint(kp, LEFT_SHOULDER, RIGHT_SHOULDER)
        has_hip, hip_mid = self._valid_midpoint(kp, LEFT_HIP, RIGHT_HIP)

        if not (has_shoulder and has_hip):
            return (
                FallFeatures(
                    valid=False,
                    torso_angle=0.0,
                    aspect_ratio=aspect_ratio,
                    hip_height_norm=0.5,
                    vertical_velocity=0.0,
                    angular_velocity=0.0,
                    motion_magnitude=0.0,
                    mean_confidence=mean_conf,
                ),
                None,
            )

        dx = float(hip_mid[0] - shoulder_mid[0])
        dy = float(hip_mid[1] - shoulder_mid[1])
        torso_angle = float(np.degrees(np.arctan2(abs(dx), max(abs(dy), 1e-6))))

        hip_y_norm = float(np.clip(hip_mid[1] / float(frame_h), 0.0, 1.0))
        hip_height_norm = float(1.0 - hip_y_norm)

        safe_dt = max(dt, 1e-3)
        vertical_velocity = 0.0
        if prev_hip_y_norm is not None:
            # Trong tọa độ ảnh, y tăng hướng xuống dưới -> dương nghĩa là đang rơi xuống
            vertical_velocity = (hip_y_norm - prev_hip_y_norm) / safe_dt

        angular_velocity = 0.0
        if prev_features is not None and prev_features.valid:
            angular_velocity = abs(torso_angle - prev_features.torso_angle) / safe_dt

        motion_magnitude = 0.0
        if prev_keypoints is not None and prev_keypoints.shape == (NUM_COCO_KEYPOINTS, 3):
            both_valid = valid_mask & (prev_keypoints[:, 2] >= self.min_keypoint_confidence)
            if np.any(both_valid):
                diffs = kp[both_valid, :2] - prev_keypoints[both_valid, :2]
                diag = float(np.hypot(frame_w, frame_h))
                motion_magnitude = float(np.mean(np.linalg.norm(diffs, axis=1)) / max(diag, 1.0))

        return (
            FallFeatures(
                valid=True,
                torso_angle=torso_angle,
                aspect_ratio=aspect_ratio,
                hip_height_norm=hip_height_norm,
                vertical_velocity=vertical_velocity,
                angular_velocity=angular_velocity,
                motion_magnitude=motion_magnitude,
                mean_confidence=mean_conf,
                bbox_height_norm=float(np.clip(box_h / float(frame_h), 0.0, 1.0)),
                torso_y_span=float(np.clip(abs(dy) / float(frame_h), 0.0, 1.0)),
            ),
            hip_y_norm,
        )


def has_recent_fall_motion(
    recent_features: Iterable[FallFeatures | tuple[float, FallFeatures]],
    min_hip_drop: float = 0.12,
    min_hip_drop_rate: float = 0.22,
    min_angle_rise: float = 28.0,
    min_angle_rise_rate: float = 45.0,
    min_bbox_drop: float = 0.12,
    min_bbox_drop_rate: float = 0.22,
    min_dt: float = 0.15,
    max_dt: float = 1.20,
    window_seconds: float = 4.0,
) -> bool:
    """Phân biệt cú té ngã đột ngột với nằm yên hoặc nằm xuống ngủ từ từ.

    Dùng trung vị trượt 3 frame để triệt nhiễu rung keypoint, sau đó kiểm tra xem
    trong `window_seconds` gần nhất có pha đổ người vừa đủ biên độ vừa đủ nhanh
    (trong khoảng `min_dt..max_dt` giây) hay không. Nằm xuống ngủ bình thường
    (từ từ trong ~1.5–2.5s) có tốc độ nhỏ hơn ngưỡng nên không kích hoạt.
    """
    timed: list[tuple[float, FallFeatures]] = []
    for idx, item in enumerate(recent_features):
        if isinstance(item, tuple):
            ts, feat = float(item[0]), item[1]
        else:
            ts, feat = idx / 30.0, item
        if feat.valid:
            timed.append((ts, feat))

    if len(timed) < 5:
        return False

    latest_t = timed[-1][0]
    timed = [(t, f) for t, f in timed if (latest_t - t) <= window_seconds]
    if len(timed) < 5:
        return False

    ts_arr = [t for t, _ in timed]
    hips_raw = [f.hip_height_norm for _, f in timed]
    angs_raw = [f.torso_angle for _, f in timed]
    bbox_raw = [f.bbox_height_norm for _, f in timed]

    # Trung vị trượt 3 frame loại bỏ hoàn toàn nhiễu spike 1 frame của YOLO
    n = len(timed)
    hips = [float(np.median(hips_raw[max(0, i - 1) : min(n, i + 2)])) for i in range(n)]
    angs = [float(np.median(angs_raw[max(0, i - 1) : min(n, i + 2)])) for i in range(n)]
    bbox = [float(np.median(bbox_raw[max(0, i - 1) : min(n, i + 2)])) for i in range(n)]

    for i in range(n):
        ti = ts_arr[i]
        for j in range(i + 1, n):
            dt = ts_arr[j] - ti
            if dt < min_dt:
                continue
            if dt > max_dt:
                break
            hip_drop = hips[i] - hips[j]
            angle_rise = angs[j] - angs[i]
            bbox_drop = bbox[i] - bbox[j]
            if (
                (hip_drop >= min_hip_drop and (hip_drop / dt) >= min_hip_drop_rate)
                or (angle_rise >= min_angle_rise and (angle_rise / dt) >= min_angle_rise_rate)
                or (bbox_drop >= min_bbox_drop and (bbox_drop / dt) >= min_bbox_drop_rate)
            ):
                return True
    return False
