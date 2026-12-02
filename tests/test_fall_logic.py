"""Unit tests cho Fall Detection feature extraction, geometric scoring và state machine."""

from __future__ import annotations

import numpy as np

from src.fall_detection.fall_classifier import aggregate_sequence, features_to_vector
from src.fall_detection.feature_extractor import FallFeatureExtractor
from src.fall_detection.geometric_scorer import GeometricScorer
from src.fall_detection.state_machine import FallState, FallStateMachine


def _make_upright_keypoints() -> np.ndarray:
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[:, 2] = 0.9
    kp[5] = [300, 150, 0.9]   # Left shoulder
    kp[6] = [340, 150, 0.9]   # Right shoulder
    kp[11] = [305, 280, 0.9]  # Left hip
    kp[12] = [335, 280, 0.9]  # Right hip
    return kp


def _make_lying_keypoints() -> np.ndarray:
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[:, 2] = 0.9
    kp[5] = [200, 410, 0.9]
    kp[6] = [200, 430, 0.9]
    kp[11] = [340, 415, 0.9]
    kp[12] = [340, 435, 0.9]
    return kp


def test_fall_features_upright_vs_lying() -> None:
    extractor = FallFeatureExtractor(min_keypoint_confidence=0.3)

    upright_feats, _ = extractor.extract(
        _make_upright_keypoints(), bbox=[280, 100, 360, 420], frame_shape=(480, 640)
    )
    assert upright_feats.valid
    assert upright_feats.torso_angle < 10.0
    assert upright_feats.aspect_ratio < 0.5

    lying_feats, _ = extractor.extract(
        _make_lying_keypoints(), bbox=[180, 390, 420, 460], frame_shape=(480, 640)
    )
    assert lying_feats.valid
    assert lying_feats.torso_angle > 80.0
    assert lying_feats.aspect_ratio > 2.0


def test_missing_keypoints_handled_safely() -> None:
    extractor = FallFeatureExtractor(min_keypoint_confidence=0.5)
    kp = _make_upright_keypoints()
    kp[:, 2] = 0.1  # Toàn bộ keypoint dưới ngưỡng tin cậy

    feats, hip_y = extractor.extract(kp, bbox=[100, 100, 200, 300], frame_shape=(480, 640))
    assert not feats.valid
    assert hip_y is None

    scorer = GeometricScorer()
    assert scorer.score(feats) == 0.0


def test_state_machine_requires_temporal_confirmation() -> None:
    sm = FallStateMachine(
        {
            "state_machine": {
                "possible_fall_threshold": 0.5,
                "possible_fall_min_frames": 3,
                "fall_confirm_threshold": 0.7,
                "fall_confirm_dwell_time": 1.0,
                "false_alarm_threshold": 0.3,
                "recovery_time_threshold": 2.0,
            }
        }
    )

    # 1 frame điểm cao đơn lẻ -> vẫn NORMAL
    assert sm.update(1, 0.9, timestamp=0.0) == FallState.NORMAL
    assert sm.update(1, 0.9, timestamp=0.2) == FallState.NORMAL
    # Frame thứ 3 -> POSSIBLE_FALL
    assert sm.update(1, 0.9, timestamp=0.4) == FallState.POSSIBLE_FALL
    # Duy trì đủ >= 1.0s kể từ 0.0 -> FALL_CONFIRMED
    assert sm.update(1, 0.85, timestamp=1.1) == FallState.FALL_CONFIRMED
    # Điểm giảm -> RECOVERING
    assert sm.update(1, 0.2, timestamp=1.5) == FallState.RECOVERING
    # Duy trì bình thường đủ >= 2.0s -> NORMAL
    assert sm.update(1, 0.1, timestamp=3.6) == FallState.NORMAL


def test_fall_classifier_sequence_aggregation() -> None:
    extractor = FallFeatureExtractor(min_keypoint_confidence=0.3)
    feats, _ = extractor.extract(
        _make_lying_keypoints(), bbox=[180, 390, 420, 460], frame_shape=(480, 640)
    )
    vec = features_to_vector(feats)
    assert vec.shape == (10,)

    seq = np.stack([vec for _ in range(15)], axis=0)
    agg = aggregate_sequence(seq)
    assert agg.shape == (1, 50)
    assert np.all(np.isfinite(agg))


def test_state_machine_ignores_static_lying_without_motion() -> None:
    sm = FallStateMachine()
    for t in (0.0, 0.2, 0.4, 0.8, 1.5, 2.0):
        # Điểm nằm ngang cao nhưng không có chuyển động rơi trước đó -> vẫn NORMAL
        assert sm.update(99, 0.85, timestamp=t, has_fall_motion=False) == FallState.NORMAL


def test_stgcn_skeleton_normalization_and_forward() -> None:
    import torch
    from src.fall_detection.stgcn import FallSTGCN, flip_skeleton_batch, normalize_skeleton_sequence

    kps = np.stack([_make_upright_keypoints() for _ in range(15)], axis=0)
    kps[:, 13, 2] = 0.05  # Khớp gối trái bị che khuất (< 0.3) -> phải bị mask về 0
    boxes = np.tile(np.array([280.0, 100.0, 360.0, 420.0], dtype=np.float32), (15, 1))

    skel = normalize_skeleton_sequence(kps, boxes, min_confidence=0.3)
    assert skel.shape == (15, 17, 5)
    assert np.all(skel[:, 13, :] == 0.0)

    flipped = flip_skeleton_batch(skel[np.newaxis, ...])
    assert flipped.shape == (1, 15, 17, 5)
    # Khớp trái (13) bị che khuất sau khi lật phải đổi sang vị trí khớp phải (14)
    assert np.all(flipped[0, :, 14, :] == 0.0)
    # Vai trái (5) và vai phải (6) đối xứng nên đảo dấu x_norm
    assert np.isclose(flipped[0, 0, 5, 0], -skel[0, 6, 0], atol=1e-6)

    model = FallSTGCN(in_channels=5, dropout=0.0)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(skel).unsqueeze(0))
    assert logits.shape == (1,)
    assert torch.isfinite(logits).all()


def test_state_machine_confirm_min_frames_blocks_single_spike() -> None:
    sm = FallStateMachine(
        {
            "state_machine": {
                "possible_fall_threshold": 0.50,
                "possible_fall_min_frames": 2,
                "fall_confirm_threshold": 0.58,
                "fall_confirm_min_frames": 2,
                "fall_confirm_dwell_time": 0.20,
                "false_alarm_threshold": 0.30,
            }
        }
    )
    assert sm.update(1, 0.52, timestamp=0.0) == FallState.NORMAL
    assert sm.update(1, 0.52, timestamp=0.1) == FallState.POSSIBLE_FALL
    # 1 frame spike >= 0.58 không đủ chốt FALL_CONFIRMED
    assert sm.update(1, 0.581, timestamp=0.3) == FallState.POSSIBLE_FALL
    # Frame thứ 2 >= 0.58 mới chốt FALL_CONFIRMED
    assert sm.update(1, 0.62, timestamp=0.35) == FallState.FALL_CONFIRMED


def test_track_id_stabilizer_preserves_id_across_fall_gap() -> None:
    from src.fall_detection.pose_estimator import TrackIdStabilizer, TrackedPerson

    stab = TrackIdStabilizer(max_lost_frames=30)
    kp = _make_upright_keypoints()

    # Frame 1: 1 người ở vùng [200, 100, 320, 400] với raw id=1
    out1 = stab.stabilize([TrackedPerson(1, [200.0, 100.0, 320.0, 400.0], kp, 0.9)], frame_idx=1)
    assert [p.track_id for p in out1] == [1]

    # Sau vài frame mất dấu, tracker re-detect gần vị trí cũ nhưng nhảy sang raw id=4 -> phải giữ stable_id=1
    out2 = stab.stabilize([TrackedPerson(4, [210.0, 220.0, 380.0, 430.0], kp, 0.7)], frame_idx=12)
    assert [p.track_id for p in out2] == [1]

    # Nếu xuất hiện thêm người khác ở xa bên phải trong cùng frame -> phải tách track_id khác
    out3 = stab.stabilize(
        [
            TrackedPerson(4, [210.0, 220.0, 380.0, 430.0], kp, 0.8),
            TrackedPerson(9, [500.0, 120.0, 610.0, 410.0], kp, 0.85),
        ],
        frame_idx=13,
    )
    assert [p.track_id for p in out3] == [1, 9]


def test_has_recent_fall_motion_rejects_lying_jitter() -> None:
    from src.fall_detection.feature_extractor import FallFeatures, has_recent_fall_motion

    def _f(angle: float, hip: float, bbox_h: float, ang_vel: float = 0.0) -> FallFeatures:
        return FallFeatures(
            valid=True,
            torso_angle=angle,
            aspect_ratio=1.0,
            hip_height_norm=hip,
            vertical_velocity=0.0,
            angular_velocity=ang_vel,
            motion_magnitude=0.0,
            mean_confidence=0.9,
            bbox_height_norm=bbox_h,
        )

    # Nằm yên từ đầu đến cuối dù keypoint rung mạnh 1 frame -> KHÔNG tính là chuyển động ngã
    lying = [(i * 0.05, _f(82.0, 0.22, 0.20)) for i in range(15)]
    lying[7] = (7 * 0.05, _f(40.0, 0.45, 0.35, ang_vel=120.0))
    assert has_recent_fall_motion(lying) is False

    # Nằm xuống ngủ từ từ trong 2.0 giây (tốc độ chậm, có kiểm soát) -> KHÔNG tính là té ngã
    gentle_sleep = [
        (i * 0.1, _f(10.0 + 3.5 * i, 0.55 - 0.015 * i, 0.65 - 0.018 * i))
        for i in range(21)
    ]
    assert has_recent_fall_motion(gentle_sleep) is False

    # Té ngã đột ngột trong ~0.4 giây (từ đứng sang nằm nhanh) -> tính là có chuyển động ngã
    fast_fall = (
        [(i * 0.05, _f(10.0, 0.55, 0.65)) for i in range(6)]
        + [(0.30 + i * 0.05, _f(10.0 + 12.0 * i, 0.55 - 0.05 * i, 0.65 - 0.06 * i)) for i in range(1, 8)]
        + [(0.70 + i * 0.05, _f(85.0, 0.20, 0.22)) for i in range(6)]
    )
    assert has_recent_fall_motion(fast_fall) is True

    # Té trên đệm ở tốc độ cam laptop thấp (~7 FPS, nằm yên ~2s sau ngã) -> vẫn phải nhớ chuyển động ngã
    low_fps_fall = (
        [(0.0, _f(10.0, 0.55, 0.65)), (0.15, _f(12.0, 0.54, 0.64)), (0.30, _f(15.0, 0.52, 0.62))]
        + [(0.50, _f(38.0, 0.42, 0.48)), (0.70, _f(65.0, 0.30, 0.34)), (0.90, _f(82.0, 0.22, 0.24))]
        + [(1.10 + i * 0.15, _f(82.0, 0.22, 0.24)) for i in range(12)]
    )
    assert has_recent_fall_motion(low_fps_fall) is True
