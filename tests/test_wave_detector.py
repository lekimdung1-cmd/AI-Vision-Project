"""Unit tests cho WaveHelpDetector (vẫy tay qua lại / lên xuống >= 3 lần, chống báo nhầm)."""

from __future__ import annotations

import numpy as np

from src.hand_gesture.wave_detector import WaveHelpDetector, count_swings


def _make_pose(wrist_xy: tuple[float, float], hand: str = "right") -> np.ndarray:
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[5] = [270.0, 180.0, 0.9]   # L shoulder
    kp[6] = [330.0, 180.0, 0.9]   # R shoulder
    kp[11] = [275.0, 300.0, 0.9]  # L hip (torso_len = 120 px)
    kp[12] = [325.0, 300.0, 0.9]  # R hip
    idx = 10 if hand == "right" else 9
    kp[idx] = [wrist_xy[0], wrist_xy[1], 0.9]
    return kp


def test_count_swings_basic() -> None:
    assert count_swings([0.0, 0.05, -0.04, 0.03, -0.02], min_swing=0.20)[0] == 0
    assert count_swings([0.0, 0.5, 0.0], min_swing=0.20)[0] == 0
    assert count_swings([0.0, 0.5, 0.8, 0.4, 0.0], min_swing=0.20)[0] == 1
    assert count_swings([-0.3, 0.3, -0.3, 0.3, -0.3], min_swing=0.20)[0] == 3


def test_wave_detector_triggers_horizontal_hello_wave() -> None:
    det = WaveHelpDetector(window_seconds=3.0, min_swings=3)
    bbox = [240.0, 120.0, 360.0, 440.0]
    # Cổ tay giơ cao hơn vai (y=120 < 180) và vẫy trái <-> phải 3 lần (~60px mỗi bên = 0.5 thân)
    xs = [280, 340, 390, 340, 280, 340, 390, 340, 280]
    triggered = False
    for i, x in enumerate(xs):
        st = det.update(1, _make_pose((float(x), 120.0), "right"), bbox, timestamp=i * 0.2)
        if st.triggered:
            triggered = True
            assert st.hand == "right"
            assert st.axis == "horizontal"
            assert st.swings >= 3
            break
    assert triggered is True


def test_wave_detector_triggers_vertical_help_wave() -> None:
    det = WaveHelpDetector(window_seconds=3.0, min_swings=3)
    bbox = [240.0, 120.0, 360.0, 440.0]
    # Cổ tay giơ cao và vẫy lên <-> xuống 3 lần (y: 170 -> 100 -> 170 -> 100 -> 170)
    ys = [170, 135, 100, 135, 170, 135, 100, 135, 170]
    triggered = False
    for i, y in enumerate(ys):
        st = det.update(1, _make_pose((360.0, float(y)), "right"), bbox, timestamp=i * 0.2)
        if st.triggered:
            triggered = True
            assert st.axis == "vertical"
            assert st.swings >= 3
            break
    assert triggered is True


def test_wave_detector_ignores_static_hand_and_walking_swing() -> None:
    det = WaveHelpDetector(window_seconds=3.0, min_swings=3)
    bbox = [240.0, 120.0, 360.0, 440.0]

    # 1) Giơ tay mở đứng yên không vẫy -> KHÔNG báo
    for i in range(15):
        st = det.update(1, _make_pose((350.0 + (i % 2) * 3.0, 120.0), "right"), bbox, timestamp=i * 0.15)
        assert st.triggered is False

    # 2) Đánh tay đi bộ phía dưới hông (y=310 >> vai y=180) dù vẫy qua lại mạnh -> KHÔNG báo
    xs = [250, 370, 250, 370, 250, 370, 250]
    for i, x in enumerate(xs):
        st = det.update(2, _make_pose((float(x), 310.0), "right"), bbox, timestamp=i * 0.2)
        assert st.triggered is False
