"""Feature Engineering cho 21 hand landmarks (vector 78 chiều)."""

from __future__ import annotations

from itertools import combinations
import numpy as np

from src.hand_gesture.normalizer import LandmarkNormalizer, NUM_HAND_LANDMARKS


FINGERTIP_INDICES = (4, 8, 12, 16, 20)
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

# Mỗi ngón gồm 2 bộ ba điểm để tính góc uốn khớp (joint bend angles)
FINGER_ANGLE_TRIPLETS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("thumb_cmc_mcp_ip", (1, 2, 3)),
    ("thumb_mcp_ip_tip", (2, 3, 4)),
    ("index_mcp_pip_dip", (5, 6, 7)),
    ("index_pip_dip_tip", (6, 7, 8)),
    ("middle_mcp_pip_dip", (9, 10, 11)),
    ("middle_pip_dip_tip", (10, 11, 12)),
    ("ring_mcp_pip_dip", (13, 14, 15)),
    ("ring_pip_dip_tip", (14, 15, 16)),
    ("pinky_mcp_pip_dip", (17, 18, 19)),
    ("pinky_pip_dip_tip", (18, 19, 20)),
)

# 4 cặp ngón kề nhau để đo góc xòe (spread angles) tại gốc cổ tay (0)
SPREAD_ANGLE_TRIPLETS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("spread_thumb_index", (4, 0, 8)),
    ("spread_index_middle", (8, 0, 12)),
    ("spread_middle_ring", (12, 0, 16)),
    ("spread_ring_pinky", (16, 0, 20)),
)

# Cặp (MCP, TIP) cho từng ngón để đo độ duỗi cục bộ
FINGER_MCP_TIP_PAIRS: tuple[tuple[str, int, int], ...] = (
    ("thumb", 2, 4),
    ("index", 5, 8),
    ("middle", 9, 12),
    ("ring", 13, 16),
    ("pinky", 17, 20),
)


def _compute_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-6) -> float:
    """Tính góc tại đỉnh b (theo radian, chuẩn hóa về [0, pi]) tạo bởi a-b-c."""
    ba = a - b
    bc = c - b
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < eps or norm_bc < eps:
        return 0.0
    cos_val = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cos_val = float(np.clip(cos_val, -1.0, 1.0))
    return float(np.arccos(cos_val))


class GestureFeatureExtractor:
    """Trích xuất vector đặc trưng 78 chiều từ 21 hand landmarks.

    Cấu trúc 78 features:
      - 42: Tọa độ (x, y) đã chuẩn hóa của 21 landmarks.
      - 10: Khoảng cách đôi (pairwise distances) giữa 5 đầu ngón tay.
      - 14: Góc khớp ngón tay (10) + góc xòe giữa các ngón (4).
      - 12: Khoảng cách đầu ngón tới cổ tay (5) + tới MCP (5) + độ rộng & tỷ lệ lòng bàn tay (2).
    """

    def __init__(self, normalizer: LandmarkNormalizer | None = None) -> None:
        self.normalizer = normalizer if normalizer is not None else LandmarkNormalizer()

    def extract(self, landmarks: np.ndarray, already_normalized: bool = False) -> np.ndarray:
        """Trích xuất vector 78 chiều từ mảng landmarks (21, 2) hoặc (21, 3)."""
        norm_lm = landmarks if already_normalized else self.normalizer.normalize(landmarks)
        xy = norm_lm[:, :2]

        # Group A: 42 normalized (x, y) coordinates
        pos_features = xy.reshape(-1)

        # Group B: 10 pairwise fingertip distances
        tip_distances = [
            float(np.linalg.norm(xy[i] - xy[j]))
            for i, j in combinations(FINGERTIP_INDICES, 2)
        ]

        # Group C: 10 joint bend angles + 4 inter-finger spread angles = 14
        bend_angles = [
            _compute_angle(xy[a], xy[b], xy[c])
            for _, (a, b, c) in FINGER_ANGLE_TRIPLETS
        ]
        spread_angles = [
            _compute_angle(xy[a], xy[b], xy[c])
            for _, (a, b, c) in SPREAD_ANGLE_TRIPLETS
        ]

        # Group D: 5 tip-to-wrist + 5 tip-to-mcp + 2 palm features = 12
        wrist = xy[0]
        tip_to_wrist = [float(np.linalg.norm(xy[idx] - wrist)) for idx in FINGERTIP_INDICES]
        tip_to_mcp = [
            float(np.linalg.norm(xy[tip] - xy[mcp]))
            for _, mcp, tip in FINGER_MCP_TIP_PAIRS
        ]

        palm_width = float(np.linalg.norm(xy[5] - xy[17]))
        palm_height = float(np.linalg.norm(xy[9] - xy[0]))
        palm_ratio = palm_width / palm_height if palm_height > 1e-6 else 0.0

        features = np.concatenate(
            [
                pos_features,
                np.asarray(tip_distances, dtype=np.float32),
                np.asarray(bend_angles, dtype=np.float32),
                np.asarray(spread_angles, dtype=np.float32),
                np.asarray(tip_to_wrist, dtype=np.float32),
                np.asarray(tip_to_mcp, dtype=np.float32),
                np.asarray([palm_width, palm_ratio], dtype=np.float32),
            ]
        )
        return features.astype(np.float32)

    @staticmethod
    def get_feature_names() -> list[str]:
        """Trả về danh sách tên 78 features theo đúng thứ tự."""
        names: list[str] = []
        for idx in range(NUM_HAND_LANDMARKS):
            names.append(f"lm_{idx}_x")
            names.append(f"lm_{idx}_y")

        for i, j in combinations(range(len(FINGERTIP_INDICES)), 2):
            names.append(f"dist_{FINGER_NAMES[i]}_{FINGER_NAMES[j]}")

        for angle_name, _ in FINGER_ANGLE_TRIPLETS:
            names.append(f"angle_{angle_name}")

        for spread_name, _ in SPREAD_ANGLE_TRIPLETS:
            names.append(f"angle_{spread_name}")

        for fname in FINGER_NAMES:
            names.append(f"dist_wrist_{fname}_tip")

        for fname, _, _ in FINGER_MCP_TIP_PAIRS:
            names.append(f"dist_mcp_{fname}_tip")

        names.extend(["palm_width", "palm_aspect_ratio"])
        return names
