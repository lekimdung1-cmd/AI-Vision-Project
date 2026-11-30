"""Bộ chấm điểm hình học (Geometric Scorer) làm baseline và tín hiệu bổ trợ cho Fall Detection."""

from __future__ import annotations

from typing import Any
import numpy as np

from src.fall_detection.feature_extractor import FallFeatures


class GeometricScorer:
    """Tính điểm nguy cơ té ngã (0.0 - 1.0) dựa trên các ngưỡng hình học và động học."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        features_cfg = cfg.get("features", {})
        weights_cfg = cfg.get("geometric_scorer", {}).get("weights", {})

        self.torso_angle_threshold = float(features_cfg.get("torso_angle_threshold", 60.0))
        self.aspect_ratio_threshold = float(features_cfg.get("aspect_ratio_threshold", 1.3))
        self.hip_height_threshold = float(features_cfg.get("hip_height_threshold", 0.4))
        self.vertical_velocity_threshold = float(
            features_cfg.get("vertical_velocity_threshold", 0.35)
        )

        self.w_torso = float(weights_cfg.get("torso_angle", 0.30))
        self.w_aspect = float(weights_cfg.get("aspect_ratio", 0.25))
        self.w_hip = float(weights_cfg.get("hip_height", 0.20))
        self.w_vel = float(weights_cfg.get("vertical_velocity", 0.15))
        self.w_motion = float(weights_cfg.get("motion_magnitude", 0.10))

    def score(self, features: FallFeatures) -> float:
        """Trả về điểm số từ 0.0 (bình thường) đến 1.0 (khả năng cao đang/đã té ngã)."""
        if not features.valid:
            return 0.0

        torso_score = float(np.clip(features.torso_angle / max(self.torso_angle_threshold, 1.0), 0.0, 1.0))
        aspect_score = float(np.clip(features.aspect_ratio / max(self.aspect_ratio_threshold, 0.1), 0.0, 1.0))

        # Hip càng thấp (gần 0), hip_score càng cao
        if features.hip_height_norm <= self.hip_height_threshold:
            hip_score = float(
                np.clip(
                    1.0 - (features.hip_height_norm / max(self.hip_height_threshold, 0.05)),
                    0.0,
                    1.0,
                )
            )
        else:
            hip_score = 0.0

        vel_score = float(
            np.clip(
                max(features.vertical_velocity, 0.0) / max(self.vertical_velocity_threshold, 0.01),
                0.0,
                1.0,
            )
        )
        motion_score = float(np.clip(features.motion_magnitude * 20.0, 0.0, 1.0))

        total_weight = self.w_torso + self.w_aspect + self.w_hip + self.w_vel + self.w_motion
        if total_weight <= 0:
            return 0.0

        raw = (
            self.w_torso * torso_score
            + self.w_aspect * aspect_score
            + self.w_hip * hip_score
            + self.w_vel * vel_score
            + self.w_motion * motion_score
        )
        return float(np.clip(raw / total_weight, 0.0, 1.0))
