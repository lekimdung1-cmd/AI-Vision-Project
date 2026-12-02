"""Video input adapter cho file video, webcam local và RTSP stream (24/7 low-latency)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import re
import threading
import time
from typing import Iterator
import numpy as np

_logger = logging.getLogger("ai_vision.video_source")
_CRED_RE = re.compile(r"(rtsp|http|https)://([^:/@\s]+):([^@\s]+)@", re.IGNORECASE)


def mask_source_credentials(source: str | int) -> str:
    """Ẩn mật khẩu trong URL RTSP/HTTP khi ghi log hoặc báo lỗi."""
    return _CRED_RE.sub(r"\1://\2:***@", str(source))


def resize_preserve_aspect(
    frame: np.ndarray, target_width: int | None, target_height: int | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Thu nhỏ frame vừa khung `(target_width, target_height)` mà vẫn giữ nguyên tỷ lệ khung hình."""
    if not target_width or not target_height:
        return frame, None
    fh, fw = frame.shape[:2]
    scale = min(float(target_width) / fw, float(target_height) / fh)
    if scale >= 1.0:
        return frame, None
    import cv2

    new_w = max(2, int(round(fw * scale)) & ~1)
    new_h = max(2, int(round(fh * scale)) & ~1)
    return cv2.resize(frame, (new_w, new_h)), frame


@dataclass(frozen=True)
class FramePacket:
    """Đóng gói một frame kèm metadata thời gian."""

    frame_index: int
    timestamp_sec: float
    frame: np.ndarray
    raw_frame: np.ndarray | None = None  # Frame gốc độ phân giải cao (khi có resize)


class VideoSource:
    """Adapter đọc frame thống nhất từ file video, webcam hoặc RTSP URL.

    Với luồng RTSP/HTTP:
    - Ép `rtsp_transport=tcp` + timeout 5s qua FFmpeg để tránh vỡ hình UDP và treo vô hạn.
    - Chạy luồng đọc nền (`drop_stale_frames=True`) chỉ giữ frame mới nhất giúp độ trễ < 0.5s
      ngay cả khi tốc độ xử lý AI thấp hơn FPS của camera.
    - Hỗ trợ tự động kết nối lại (`max_reconnects=0` = thử kết nối lại vô hạn cho chạy 24/7).
    """

    def __init__(
        self,
        source: str | int,
        target_width: int | None = None,
        target_height: int | None = None,
        max_reconnects: int = 0,
        reconnect_delay: float = 3.0,
        capture_width: int | None = None,
        capture_height: int | None = None,
        rtsp_transport: str = "tcp",
        rtsp_timeout_ms: int = 5000,
        drop_stale_frames: bool = True,
    ) -> None:
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.target_width = target_width
        self.target_height = target_height
        self.capture_width = capture_width
        self.capture_height = capture_height
        self.max_reconnects = max(0, int(max_reconnects))
        self.reconnect_delay = float(reconnect_delay)
        self.rtsp_transport = str(rtsp_transport).lower()
        self.rtsp_timeout_ms = max(1000, int(rtsp_timeout_ms))
        self.is_network_stream = isinstance(self.source, str) and self.source.lower().startswith(
            ("rtsp://", "http://", "https://")
        )
        self.is_live = isinstance(self.source, int) or self.is_network_stream
        self.drop_stale_frames = bool(drop_stale_frames) and self.is_network_stream

        self._cap = None
        self.fps: float = 30.0
        self.frame_width: int = 0
        self.frame_height: int = 0

        self._stop_event = threading.Event()
        self._frame_ready = threading.Event()
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_seq: int = 0
        self._reader_thread: threading.Thread | None = None
        self._reader_failed = False

    def _open_capture(self):
        import cv2

        if self.is_network_stream:
            timeout_us = self.rtsp_timeout_ms * 1000
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"rtsp_transport;{self.rtsp_transport}|stimeout;{timeout_us}|max_delay;500000"
            )
            cap = cv2.VideoCapture(str(self.source), cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(self.source)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Không thể mở nguồn video: {mask_source_credentials(self.source)}")

        if isinstance(self.source, int) and self.capture_width and self.capture_height:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.capture_width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.capture_height))
        if self.is_live:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def open(self) -> None:
        """Mở nguồn video (lazy-import OpenCV khi chạy thực tế)."""
        try:
            import cv2
        except ImportError as exc:
            raise ImportError("Thiếu 'opencv-python'. Hãy cài đặt trước khi đọc video.") from exc

        self._cap = self._open_capture()
        raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = raw_fps if 1.0 < raw_fps <= 120.0 else 30.0
        self.frame_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.frame_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    def _reader_loop(self) -> None:
        """Luồng nền đọc liên tục luồng RTSP, chỉ giữ frame mới nhất và tự reconnect khi mất mạng."""
        reconnects = 0
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None or not cap.isOpened():
                ok, frame = False, None
            else:
                ok, frame = cap.read()

            if ok and frame is not None:
                reconnects = 0
                with self._lock:
                    self._latest_frame = frame
                    self._latest_seq += 1
                self._frame_ready.set()
                continue

            if self._stop_event.is_set():
                break

            if self.max_reconnects > 0 and reconnects >= self.max_reconnects:
                _logger.error("Mất kết nối RTSP quá %d lần, dừng đọc: %s", self.max_reconnects, mask_source_credentials(self.source))
                self._reader_failed = True
                self._frame_ready.set()
                break

            reconnects += 1
            _logger.warning(
                "Mất tín hiệu RTSP (%s), thử kết nối lại lần %d sau %.1fs...",
                mask_source_credentials(self.source),
                reconnects,
                self.reconnect_delay,
            )
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            if self._stop_event.wait(self.reconnect_delay):
                break
            try:
                self._cap = self._open_capture()
            except RuntimeError:
                continue

    def _iter_rtsp_latest(self) -> Iterator[FramePacket]:
        self._stop_event.clear()
        self._frame_ready.clear()
        self._reader_failed = False
        self._latest_frame = None
        self._latest_seq = 0
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()

        idx = 0
        last_seq = 0
        start_wall = time.monotonic()
        try:
            while not self._stop_event.is_set():
                if not self._frame_ready.wait(timeout=1.0):
                    if self._reader_failed:
                        break
                    continue
                if self._reader_failed:
                    break
                with self._lock:
                    seq = self._latest_seq
                    frame = self._latest_frame
                    if seq == last_seq or frame is None:
                        self._frame_ready.clear()
                        continue
                    last_seq = seq
                    frame_copy = frame
                    self._frame_ready.clear()

                proc, raw = resize_preserve_aspect(frame_copy, self.target_width, self.target_height)
                yield FramePacket(
                    frame_index=idx,
                    timestamp_sec=time.monotonic() - start_wall,
                    frame=proc,
                    raw_frame=raw,
                )
                idx += 1
        finally:
            self.close()

    def frames(self) -> Iterator[FramePacket]:
        """Sinh lần lượt từng `FramePacket` và tự giải phóng tài nguyên khi kết thúc."""
        if self._cap is None:
            self.open()
        assert self._cap is not None

        if self.drop_stale_frames:
            yield from self._iter_rtsp_latest()
            return

        idx = 0
        reconnects = 0
        start_wall = time.monotonic()
        try:
            while self._cap is not None and self._cap.isOpened():
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    if self.is_live and (self.max_reconnects == 0 or reconnects < self.max_reconnects):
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
                proc, raw = resize_preserve_aspect(frame, self.target_width, self.target_height)
                ts = (time.monotonic() - start_wall) if self.is_live else (idx / self.fps)
                yield FramePacket(
                    frame_index=idx,
                    timestamp_sec=ts,
                    frame=proc,
                    raw_frame=raw,
                )
                idx += 1
        finally:
            self.close()

    def close(self) -> None:
        """Dừng luồng đọc nền (nếu có) và giải phóng VideoCapture."""
        self._stop_event.set()
        self._frame_ready.set()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            if threading.current_thread() is not self._reader_thread:
                self._reader_thread.join(timeout=2.0)
        self._reader_thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
