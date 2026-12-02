"""Unit tests cho ROI cổ tay (dò bàn tay ở xa trên frame độ phân giải cao)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.hand_gesture.roi import compute_hand_rois, detect_hands_with_rois, map_roi_landmarks


@dataclass
class _Person:
    track_id: int
    bbox: list[float]
    keypoints: np.ndarray


@dataclass
class _Det:
    landmarks: np.ndarray
    handedness: str = "Right"
    score: float = 0.9


def _person_kps(wrist_l=(250.0, 200.0), wrist_r=(390.0, 200.0)) -> np.ndarray:
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[5] = [290, 150, 0.9]   # vai trái
    kp[6] = [350, 150, 0.9]   # vai phải
    kp[7] = [270, 180, 0.9]   # khuỷu trái
    kp[8] = [370, 180, 0.9]   # khuỷu phải
    kp[9] = [*wrist_l, 0.9]
    kp[10] = [*wrist_r, 0.9]
    return kp


def test_rois_are_square_inside_raw_frame_and_scaled() -> None:
    # Frame xử lý 640x480, frame gốc 4K 3840x2160 -> sx=6, sy=4.5
    rois = compute_hand_rois(
        _person_kps(), [260, 100, 380, 400], raw_shape=(2160, 3840), scale_xy=(6.0, 4.5)
    )
    assert len(rois) == 2
    for roi in rois:
        x1, y1, x2, y2 = roi.box
        assert 0 <= x1 < x2 <= 3840 and 0 <= y1 < y2 <= 2160
        assert abs((x2 - x1) - (y2 - y1)) <= 1
    # Cổ tay trái ở (250*6, 200*4.5) phải nằm trong ROI của nó
    left = next(r for r in rois if 9 in r.anchors)
    ax, ay = left.anchors[9]
    assert (ax, ay) == (1500.0, 900.0)
    assert left.box[0] <= ax <= left.box[2] and left.box[1] <= ay <= left.box[3]


def test_close_wrists_are_merged_into_one_roi() -> None:
    kp = _person_kps(wrist_l=(318.0, 220.0), wrist_r=(322.0, 220.0))
    rois = compute_hand_rois(kp, [260, 100, 380, 400], raw_shape=(480, 640))
    assert len(rois) == 1
    assert set(rois[0].anchors) == {9, 10}


def test_map_roi_landmarks_back_to_full_frame() -> None:
    lm = np.array([[0.5, 0.5, 0.1]] * 21, dtype=np.float32)
    out = map_roi_landmarks(lm, (1000, 500, 1200, 700), raw_shape=(2160, 3840))
    assert np.isclose(out[0, 0], 1100 / 3840)
    assert np.isclose(out[0, 1], 600 / 2160)
    assert np.isclose(out[0, 2], 0.1 * 200 / 3840)


class _FakeLandmarker:
    """Trả 1 bàn tay ở tâm mỗi ROI; ghi lại các ROI được gọi."""

    def __init__(self) -> None:
        self.roi_calls: list[tuple[int, int, int, int]] = []
        self.full_calls = 0

    def detect_in_roi(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> list[_Det]:
        self.roi_calls.append(box)
        h, w = frame.shape[:2]
        cx, cy = 0.5 * (box[0] + box[2]) / w, 0.5 * (box[1] + box[3]) / h
        return [_Det(landmarks=np.tile([cx, cy, 0.0], (21, 1)).astype(np.float32))]

    def detect(self, frame: np.ndarray) -> list[_Det]:
        self.full_calls += 1
        return [_Det(landmarks=np.full((21, 3), 0.5, dtype=np.float32))]


def test_detect_hands_assigns_keys_per_person_and_wrist() -> None:
    raw = np.zeros((2160, 3840, 3), dtype=np.uint8)
    person = _Person(7, [260, 100, 380, 400], _person_kps())
    lm = _FakeLandmarker()
    hands = detect_hands_with_rois(lm, raw, (480, 640), [person], {"enabled": True})
    assert sorted(h.key for h in hands) == [709, 710]
    assert all(h.person_id == 7 for h in hands)
    assert lm.full_calls == 0


def test_detect_hands_falls_back_to_full_frame_without_persons() -> None:
    raw = np.zeros((480, 640, 3), dtype=np.uint8)
    lm = _FakeLandmarker()
    hands = detect_hands_with_rois(lm, raw, (480, 640), [], {"enabled": True})
    assert [h.key for h in hands] == [-1]
    assert lm.full_calls == 1 and not lm.roi_calls


def test_detect_hands_falls_back_when_roi_misses() -> None:
    class _EmptyRoiLandmarker(_FakeLandmarker):
        def detect_in_roi(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> list[_Det]:
            self.roi_calls.append(box)
            return []

    raw = np.zeros((1080, 1920, 3), dtype=np.uint8)
    proc = np.zeros((360, 640, 3), dtype=np.uint8)
    person = _Person(1, [260, 100, 380, 400], _person_kps())
    lm = _EmptyRoiLandmarker()
    hands = detect_hands_with_rois(lm, raw, (360, 640), [person], {"enabled": True}, fallback_frame=proc)
    assert len(hands) == 1
    assert hands[0].person_id == 1 and hands[0].key in (109, 110)
    assert lm.full_calls == 1 and len(lm.roi_calls) == 0
