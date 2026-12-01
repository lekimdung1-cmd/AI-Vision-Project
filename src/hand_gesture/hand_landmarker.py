"""Wrapper cho MediaPipe Hand Landmarker trích xuất 21 landmarks 3D."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from src.common.config import resolve_path


@dataclass(frozen=True)
class HandDetection:
    """Kết quả phát hiện một bàn tay từ MediaPipe."""

    landmarks: np.ndarray  # Shape (21, 3): x, y, z (normalized image coords)
    handedness: str
    score: float


class HandLandmarkerWrapper:
    """Đóng gói MediaPipe Tasks HandLandmarker để dùng trong pipeline."""

    def __init__(
        self,
        model_path: str | Path = "models/hand_gesture/hand_landmarker.task",
        num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as exc:
            raise ImportError(
                "Thiếu 'mediapipe'. Hãy cài đặt 'mediapipe>=0.10.14' trong môi trường chạy."
            ) from exc

        resolved_model = resolve_path(model_path)
        if not resolved_model.exists():
            raise FileNotFoundError(f"Không tìm thấy model MediaPipe tại: {resolved_model}")

        self._mp = mp
        base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=int(num_hands),
            min_hand_detection_confidence=float(min_detection_confidence),
            min_hand_presence_confidence=float(min_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._detector = mp_vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr_frame: np.ndarray) -> list[HandDetection]:
        """Phát hiện bàn tay và trích xuất 21 landmarks từ frame BGR."""
        import cv2

        rgb = np.ascontiguousarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect(mp_image)

        detections: list[HandDetection] = []
        if not result.hand_landmarks:
            return detections

        for idx, hand_lm in enumerate(result.hand_landmarks):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lm], dtype=np.float32)
            handedness = "Unknown"
            score = 0.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                handedness = str(result.handedness[idx][0].category_name)
                score = float(result.handedness[idx][0].score)
            detections.append(
                HandDetection(landmarks=coords, handedness=handedness, score=score)
            )
        return detections

    def detect_in_roi(
        self, bgr_frame: np.ndarray, box: tuple[int, int, int, int]
    ) -> list[HandDetection]:
        """Dò bàn tay trong ROI của frame gốc; landmarks trả về chuẩn hoá theo toàn frame."""
        from src.hand_gesture.roi import map_roi_landmarks

        x1, y1, x2, y2 = box
        crop = bgr_frame[y1:y2, x1:x2]
        if crop.size == 0:
            return []
        raw_shape = bgr_frame.shape[:2]
        return [
            HandDetection(
                landmarks=map_roi_landmarks(d.landmarks, box, raw_shape),
                handedness=d.handedness,
                score=d.score,
            )
            for d in self.detect(crop)
        ]
