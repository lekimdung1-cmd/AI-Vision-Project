"""Video input adapter cho file video, webcam local và RTSP stream."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator
import numpy as np


@dataclass(frozen=True)
class FramePacket:
    """Đóng gói một frame kèm metadata thời gian."""

    frame_index: int
    timestamp_sec: float
    frame: np.ndarray


class VideoSource:
    """Adapter đọc frame thống nhất từ file video, webcam hoặc RTSP URL."""

    def __init__(
        self,
        source: str | int,
        target_width: int | None = None,
        target_height: int | None = None,
    ) -> None:
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.target_width = target_width
        self.target_height = target_height
        self._cap = None
        self.fps: float = 30.0

    def open(self) -> None:
        """Mở nguồn video (lazy-import OpenCV khi chạy thực tế)."""
        try:
            import cv2
        except ImportError as exc:
            raise ImportError("Thiếu 'opencv-python'. Hãy cài đặt trước khi đọc video.") from exc

        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Không thể mở nguồn video: {self.source}")

        raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = raw_fps if raw_fps > 1.0 else 30.0

    def frames(self) -> Iterator[FramePacket]:
        """Sinh lần lượt từng `FramePacket` và tự giải phóng tài nguyên khi kết thúc."""
        if self._cap is None:
            self.open()
        assert self._cap is not None

        import cv2

        idx = 0
        try:
            while self._cap.isOpened():
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    break
                if self.target_width and self.target_height:
                    frame = cv2.resize(frame, (self.target_width, self.target_height))
                yield FramePacket(
                    frame_index=idx,
                    timestamp_sec=idx / self.fps,
                    frame=frame,
                )
                idx += 1
        finally:
            self.close()

    def close(self) -> None:
        """Giải phóng VideoCapture."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
