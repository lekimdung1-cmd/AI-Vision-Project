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
    recent_features: Iterable[FallFeatures],
    min_hip_drop: float = 0.10,
    min_angle_rise: float = 25.0,
    min_bbox_drop: float = 0.10,
) -> bool:
    """Kiểm tra có sự chuyển đổi tư thế thực sự (đứng/ngồi → ngã) qua trung vị đầu–cuối cửa sổ.

    Dùng trung vị giữa nhóm frame đầu và nhóm frame cuối thay vì vận tốc từng frame
    để tránh nhiễu rung keypoint YOLO kích hoạt nhầm khi người nằm yên từ đầu đến cuối.
    """
    valid = [f for f in recent_features if f.valid]
    if len(valid) < 6:
        return False

    k = max(3, len(valid) // 3)
    early = valid[:k]
    late = valid[-k:]

    hip_drop = float(np.median([f.hip_height_norm for f in early])) - float(
        np.median([f.hip_height_norm for f in late])
    )
    angle_rise = float(np.median([f.torso_angle for f in late])) - float(
        np.median([f.torso_angle for f in early])
    )
    bbox_drop = float(np.median([f.bbox_height_norm for f in early])) - float(
        np.median([f.bbox_height_norm for f in late])
    )
    return hip_drop >= min_hip_drop or angle_rise >= min_angle_rise or bbox_drop >= min_bbox_drop
