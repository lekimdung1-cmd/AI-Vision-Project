"""Wrapper cho Ultralytics YOLO Pose kết hợp Person Tracking (BoT-SORT / ByteTrack)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class TrackedPerson:
    """Thông tin một người được phát hiện và theo dõi qua frame."""

    track_id: int
    bbox: list[float]       # [x1, y1, x2, y2]
    keypoints: np.ndarray   # Shape (17, 3): x, y, confidence
    confidence: float


class PoseEstimator:
    """Đóng gói YOLO Pose + Tracker (mặc định BoT-SORT) với lazy-import."""

    def __init__(
        self,
        model_path: str | Path = "yolo11n-pose.pt",
        confidence: float = 0.5,
        iou: float = 0.45,
        tracker: str = "botsort.yaml",
        device: str = "auto",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Thiếu 'ultralytics'. Hãy cài đặt 'ultralytics>=8.1.0' trong môi trường chạy."
            ) from exc

        self.device = self._resolve_device(device)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.tracker = tracker
        self._model = YOLO(str(model_path))

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Tự động chọn CUDA nếu khả dụng, ngược lại fallback về CPU."""
        if device != "auto":
            return device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def track(self, bgr_frame: np.ndarray) -> list[TrackedPerson]:
        """Chạy YOLO Pose tracking trên 1 frame BGR và trả về danh sách `TrackedPerson`."""
        results = self._model.track(
            source=bgr_frame,
            persist=True,
            tracker=self.tracker,
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return []

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        track_ids = (
            res.boxes.id.int().cpu().numpy()
            if res.boxes.id is not None
            else np.arange(len(boxes_xyxy))
        )
        kps_data = res.keypoints.data.cpu().numpy()  # (N, 17, 3)

        persons: list[TrackedPerson] = []
        for idx in range(len(boxes_xyxy)):
            persons.append(
                TrackedPerson(
                    track_id=int(track_ids[idx]),
                    bbox=[float(v) for v in boxes_xyxy[idx]],
                    keypoints=np.asarray(kps_data[idx], dtype=np.float32),
                    confidence=float(confs[idx]),
                )
            )
        return persons
