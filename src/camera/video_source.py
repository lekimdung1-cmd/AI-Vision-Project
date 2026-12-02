"""Video input adapter cho file video, webcam local và RTSP stream."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Iterator
import numpy as np


@dataclass(frozen=True)
class FramePacket:
    """Đóng gói một frame kèm metadata thời gian."""

    frame_index: int
    timestamp_sec: float
    frame: np.ndarray
    raw_frame: np.ndarray | None = None  # Frame gốc độ phân giải cao (khi có resize)


class VideoSource:
    """Adapter đọc frame thống nhất từ file video, webcam hoặc RTSP URL."""

    def __init__(
        self,
        source: str | int,
        target_width: int | None = None,
        target_height: int | None = None,
        max_reconnects: int = 5,
        reconnect_delay: float = 2.0,
        capture_width: int | None = None,
        capture_height: int | None = None,
    ) -> None:
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.target_width = target_width
        self.target_height = target_height
        self.capture_width = capture_width
        self.capture_height = capture_height
        self.max_reconnects = max(0, int(max_reconnects))
        self.reconnect_delay = float(reconnect_delay)
        self.is_live = isinstance(self.source, int) or (
            isinstance(self.source, str)
            and self.source.lower().startswith(("rtsp://", "http://", "https://"))
        )
        self._cap = None
        self.fps: float = 30.0
        self.frame_width: int = 0
        self.frame_height: int = 0

    def open(self) -> None:
        """Mở nguồn video (lazy-import OpenCV khi chạy thực tế)."""
        try:
            import cv2
        except ImportError as exc:
            raise ImportError("Thiếu 'opencv-python'. Hãy cài đặt trước khi đọc video.") from exc

        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Không thể mở nguồn video: {self.source}")
        if isinstance(self.source, int) and self.capture_width and self.capture_height:
            # Webcam USB: yêu cầu MJPG + độ phân giải cao (driver tự chọn mức gần nhất được hỗ trợ)
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.capture_width))
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.capture_height))
        if self.is_live:
            # Giảm độ trễ đệm OpenCV/FFmpeg trên luồng webcam và RTSP
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = raw_fps if raw_fps > 1.0 else 30.0
        self.frame_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.frame_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    def frames(self) -> Iterator[FramePacket]:
        """Sinh lần lượt từng `FramePacket` và tự giải phóng tài nguyên khi kết thúc."""
        if self._cap is None:
            self.open()
        assert self._cap is not None

        import cv2

        idx = 0
        reconnects = 0
        start_wall = time.monotonic()
        try:
            while self._cap is not None and self._cap.isOpened():
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    if self.is_live and reconnects < self.max_reconnects:
                        reconnects += 1
                        self.close()
                        time.sleep(self.reconnect_delay)
                        try:
                            self.open()
                            continue
                        except RuntimeError:
                            continue
                    break
                reconnects = 0
                raw = None
                if self.target_width and self.target_height:
                    fh, fw = frame.shape[:2]
                    scale = min(float(self.target_width) / fw, float(self.target_height) / fh)
                    if scale < 1.0:
                        # Giữ nguyên tỷ lệ khung hình (tránh làm méo video dọc 9:16 điện thoại hay 16:9)
                        new_w = max(2, int(round(fw * scale)) & ~1)
                        new_h = max(2, int(round(fh * scale)) & ~1)
                        raw = frame
                        frame = cv2.resize(frame, (new_w, new_h))
                ts = (time.monotonic() - start_wall) if self.is_live else (idx / self.fps)
                yield FramePacket(
                    frame_index=idx,
                    timestamp_sec=ts,
                    frame=frame,
                    raw_frame=raw,
                )
                idx += 1
        finally:
            self.close()

    def close(self) -> None:
        """Giải phóng VideoCapture."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
