"""Wrapper cho MediaPipe Hand Landmarker trích xuất 21 landmarks 3D."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import urllib.request
import numpy as np

from src.common.config import resolve_path

GESTURE_RECOGNIZER_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/1/gesture_recognizer.task"
)

GOOGLE_GESTURE_MAP: dict[str, str] = {
    "Open_Palm": "OPEN_PALM",
    "Closed_Fist": "FIST",
    "Thumb_Up": "THUMBS_UP",
    "Pointing_Up": "POINTING",
    "Victory": "VICTORY",
    "Thumb_Down": "THUMBS_DOWN",
    "ILoveYou": "I_LOVE_YOU",
}


def map_google_gesture(
    category_name: str,
    score: float,
    min_score: float = 0.45,
    unknown_label: str = "UNKNOWN",
) -> str:
    """Chuyển tên cử chỉ của Google MediaPipe GestureRecognizer về nhãn hệ thống."""
    if not category_name or category_name == "None" or float(score) < float(min_score):
        return unknown_label
    return GOOGLE_GESTURE_MAP.get(category_name, unknown_label)


@dataclass(frozen=True)
class HandDetection:
    """Kết quả phát hiện một bàn tay (và cử chỉ pre-trained nếu dùng GestureRecognizer)."""

    landmarks: np.ndarray  # Shape (21, 3): x, y, z (normalized image coords)
    handedness: str
    score: float
    gesture_label: str | None = None
    gesture_score: float = 0.0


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
                gesture_label=d.gesture_label,
                gesture_score=d.gesture_score,
            )
            for d in self.detect(crop)
        ]


class GestureRecognizerWrapper:
    """Đóng gói Google MediaPipe GestureRecognizer pre-trained (Apache 2.0, không cần tự train)."""

    def __init__(
        self,
        model_path: str | Path = "models/hand_gesture/gesture_recognizer.task",
        num_hands: int = 2,
        min_detection_confidence: float = 0.35,
        min_presence_confidence: float = 0.35,
        min_tracking_confidence: float = 0.35,
        min_gesture_score: float = 0.45,
        unknown_label: str = "UNKNOWN",
        auto_download: bool = True,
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
            if not auto_download:
                raise FileNotFoundError(f"Không tìm thấy model GestureRecognizer tại: {resolved_model}")
            resolved_model.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(GESTURE_RECOGNIZER_URL, str(resolved_model))

        self._mp = mp
        self.min_gesture_score = float(min_gesture_score)
        self.unknown_label = str(unknown_label)
        base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
        options = mp_vision.GestureRecognizerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=int(num_hands),
            min_hand_detection_confidence=float(min_detection_confidence),
            min_hand_presence_confidence=float(min_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._recognizer = mp_vision.GestureRecognizer.create_from_options(options)

    def detect(self, bgr_frame: np.ndarray) -> list[HandDetection]:
        """Phát hiện bàn tay, 21 landmarks và nhận diện cử chỉ trực tiếp bằng model của Google."""
        import cv2

        rgb = np.ascontiguousarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._recognizer.recognize(mp_image)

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

            g_label = self.unknown_label
            g_score = 0.0
            if result.gestures and idx < len(result.gestures) and result.gestures[idx]:
                raw_name = str(result.gestures[idx][0].category_name)
                g_score = float(result.gestures[idx][0].score)
                g_label = map_google_gesture(
                    raw_name,
                    g_score,
                    min_score=self.min_gesture_score,
                    unknown_label=self.unknown_label,
                )

            detections.append(
                HandDetection(
                    landmarks=coords,
                    handedness=handedness,
                    score=score,
                    gesture_label=g_label,
                    gesture_score=g_score,
                )
            )
        return detections

    def detect_in_roi(
        self, bgr_frame: np.ndarray, box: tuple[int, int, int, int]
    ) -> list[HandDetection]:
        """Dò & nhận diện cử chỉ trong ROI cổ tay trên frame gốc; landmarks đổi về toàn frame."""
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
                gesture_label=d.gesture_label,
                gesture_score=d.gesture_score,
            )
            for d in self.detect(crop)
        ]
