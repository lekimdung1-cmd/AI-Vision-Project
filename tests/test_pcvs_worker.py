"""Unit tests cho PCVS AI worker adapter (vùng BED/IGNORE, SpatialPersonTracker, payload)."""

from __future__ import annotations

import numpy as np

from scripts.pcvs_ai_worker import PcvsAlert, SpatialPersonTracker, in_zone


def test_pcvs_zones_bed_and_ignore() -> None:
    zones = [
        {"type": "BED", "points": [[0.1, 0.5], [0.5, 0.5], [0.5, 0.9], [0.1, 0.9]]},
        {"type": "IGNORE", "points": [{"x": 0.7, "y": 0.1}, {"x": 0.95, "y": 0.1}, {"x": 0.95, "y": 0.4}, {"x": 0.7, "y": 0.4}]},
    ]
    assert in_zone(0.3, 0.7, zones, "BED") is True
    assert in_zone(0.3, 0.7, zones, "IGNORE") is False
    assert in_zone(0.8, 0.2, zones, "IGNORE") is True
    assert in_zone(0.6, 0.6, zones, "BED") is False


def test_spatial_person_tracker_keeps_id_across_reordered_detections() -> None:
    tracker = SpatialPersonTracker(max_lost_sec=3.0)
    kp = np.zeros((17, 3), dtype=np.float32)

    p1 = tracker.update([([100.0, 100.0, 200.0, 350.0], kp, 0.9), ([400.0, 100.0, 500.0, 350.0], kp, 0.9)], now=0.0)
    assert [p.track_id for p in p1] == [1, 2]

    # Thứ tự phát hiện bị đảo ngược ở frame sau -> ID vẫn phải giữ nguyên theo vị trí
    p2 = tracker.update([([405.0, 102.0, 505.0, 352.0], kp, 0.85), ([102.0, 98.0, 202.0, 348.0], kp, 0.88)], now=0.1)
    assert [p.track_id for p in p2] == [2, 1]


def test_pcvs_alert_payload_matches_server_schema() -> None:
    fall_alert = PcvsAlert(0.88, "critical", 0.5, "ensemble_fall", {"kind": "fall", "person_id": 1})
    body = fall_alert.to_payload("CAM_01")
    assert body["cameraCode"] == "CAM_01"
    assert body["kind"] == "fall"
    assert body["severity"] == "critical"

    wave_alert = PcvsAlert(0.91, "high", 1.6, "emergency_gesture", {"kind": "wave", "gesture": "OPEN_PALM"})
    body2 = wave_alert.to_payload("CAM_01")
    assert body2["kind"] == "wave"
    assert body2["features"]["gesture"] == "OPEN_PALM"
