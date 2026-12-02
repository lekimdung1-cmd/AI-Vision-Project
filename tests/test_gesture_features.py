"""Unit tests cho Hand Gesture LandmarkNormalizer và GestureFeatureExtractor."""

from __future__ import annotations

import numpy as np
import pytest

from src.hand_gesture.feature_extractor import GestureFeatureExtractor
from src.hand_gesture.gesture_classifier import EmergencyGestureMonitor, TemporalSmoother
from src.hand_gesture.normalizer import LandmarkNormalizer


def _make_sample_hand() -> np.ndarray:
    """Tạo bàn tay giả lập 21 landmarks hợp lệ."""
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0] = [0.5, 0.8, 0.0]   # Wrist
    lm[9] = [0.5, 0.6, 0.0]   # Middle MCP (ref bone = 0.2)
    for i in range(1, 21):
        if i != 9:
            lm[i] = [0.4 + 0.01 * i, 0.7 - 0.02 * (i % 5), -0.01 * i]
    return lm


def test_normalizer_wrist_at_origin_and_scale_invariance() -> None:
    normalizer = LandmarkNormalizer()
    hand = _make_sample_hand()
    norm1 = normalizer.normalize(hand)

    assert np.allclose(norm1[0], [0.0, 0.0, 0.0], atol=1e-6)
    assert np.isclose(np.linalg.norm(norm1[9, :2]), 1.0, atol=1e-5)

    # Dịch chuyển + phóng đại 2.5 lần -> kết quả sau chuẩn hóa phải giống hệt
    shifted_scaled = hand * 2.5 + np.array([10.0, -3.0, 1.0], dtype=np.float32)
    norm2 = normalizer.normalize(shifted_scaled)
    assert np.allclose(norm1, norm2, atol=1e-5)


def test_normalizer_invalid_shape_and_nan() -> None:
    normalizer = LandmarkNormalizer()
    with pytest.raises(ValueError):
        normalizer.normalize(np.zeros((20, 3), dtype=np.float32))

    bad = _make_sample_hand()
    bad[3, 0] = np.nan
    with pytest.raises(ValueError):
        normalizer.normalize(bad)


def test_feature_extractor_78_dimensions() -> None:
    extractor = GestureFeatureExtractor()
    hand = _make_sample_hand()
    feats = extractor.extract(hand)
    names = extractor.get_feature_names()

    assert feats.shape == (78,)
    assert len(names) == 78
    assert np.all(np.isfinite(feats))


def test_temporal_smoother_majority_vote() -> None:
    smoother = TemporalSmoother(window_size=5)
    for label in ("THUMBS_UP", "THUMBS_UP", "OPEN_PALM", "THUMBS_UP", "UNKNOWN"):
        out = smoother.update(label)
    assert out == "THUMBS_UP"


def test_emergency_gesture_monitor_requires_hold() -> None:
    mon = EmergencyGestureMonitor(emergency_labels=["OPEN_PALM"], hold_seconds=1.5, min_confidence=0.75)
    assert mon.update(0, "OPEN_PALM", 0.90, 0.0) == (False, 0.0)
    assert mon.update(0, "OPEN_PALM", 0.90, 1.0) == (False, 1.0)
    triggered, held = mon.update(0, "OPEN_PALM", 0.90, 1.6)
    assert triggered is True
    assert held >= 1.5

    # Đổi sang cử chỉ khác -> reset bộ đếm
    assert mon.update(0, "FIST", 0.95, 1.8) == (False, 0.0)
    assert mon.update(0, "OPEN_PALM", 0.90, 2.0) == (False, 0.0)


def test_emergency_gesture_monitor_tolerates_brief_blink() -> None:
    mon = EmergencyGestureMonitor(
        emergency_labels=["OPEN_PALM"],
        hold_seconds=1.5,
        min_confidence=0.55,
        max_gap_seconds=0.5,
    )
    assert mon.update(0, "OPEN_PALM", 0.80, 0.0) == (False, 0.0)
    assert mon.update(0, "OPEN_PALM", 0.80, 0.8) == (False, 0.8)
    # Chớp UNKNOWN 0.2s không được reset bộ đếm
    trig, held = mon.update(0, "UNKNOWN", 0.40, 1.0)
    assert trig is False and held >= 0.99
    # Giữ tiếp đến 1.6s -> kích hoạt
    trig, held = mon.update(0, "OPEN_PALM", 0.70, 1.6)
    assert trig is True and held >= 1.5
    # Đổi hẳn sang FIST vẫn reset ngay
    assert mon.update(0, "FIST", 0.90, 1.7) == (False, 0.0)


def test_map_google_gesture_labels() -> None:
    from src.hand_gesture.hand_landmarker import map_google_gesture

    assert map_google_gesture("Open_Palm", 0.85, min_score=0.5) == "OPEN_PALM"
    assert map_google_gesture("Closed_Fist", 0.90, min_score=0.5) == "FIST"
    assert map_google_gesture("Thumb_Up", 0.75, min_score=0.5) == "THUMBS_UP"
    assert map_google_gesture("Open_Palm", 0.30, min_score=0.5) == "UNKNOWN"
    assert map_google_gesture("None", 0.99, min_score=0.5) == "UNKNOWN"
