"""Unit tests cho VideoSource (ẩn mật khẩu RTSP, nhận diện luồng live/network, giữ tỷ lệ khung hình)."""

from __future__ import annotations

import numpy as np

from src.camera.video_source import VideoSource, mask_source_credentials, resize_preserve_aspect


def test_mask_source_credentials_hides_password() -> None:
    url = "rtsp://admin:SuperSecret123@192.168.1.50:554/Streaming/Channels/101"
    masked = mask_source_credentials(url)
    assert "SuperSecret123" not in masked
    assert masked == "rtsp://admin:***@192.168.1.50:554/Streaming/Channels/101"
    assert mask_source_credentials(0) == "0"


def test_video_source_rtsp_flags() -> None:
    rtsp = VideoSource("rtsp://admin:pass@10.0.0.5:554/stream1")
    assert rtsp.is_live is True
    assert rtsp.is_network_stream is True
    assert rtsp.drop_stale_frames is True

    cam = VideoSource("0")
    assert cam.source == 0
    assert cam.is_live is True
    assert cam.is_network_stream is False
    assert cam.drop_stale_frames is False

    file_src = VideoSource("sample.mp4")
    assert file_src.is_live is False
    assert file_src.is_network_stream is False
    assert file_src.drop_stale_frames is False


def test_resize_preserve_aspect_handles_portrait_and_landscape() -> None:
    # Portrait phone 1080x1920 -> fit 640x480 => 270x480 (giữ tỷ lệ 9:16)
    portrait = np.zeros((1920, 1080, 3), dtype=np.uint8)
    proc, raw = resize_preserve_aspect(portrait, 640, 480)
    assert raw is portrait
    assert proc.shape == (480, 270, 3)

    # Landscape 1920x1080 -> fit 640x480 => 640x360 (giữ tỷ lệ 16:9)
    landscape = np.zeros((1080, 1920, 3), dtype=np.uint8)
    proc2, raw2 = resize_preserve_aspect(landscape, 640, 480)
    assert raw2 is landscape
    assert proc2.shape == (360, 640, 3)
