"""Bộ phân loại Fall Detection dựa trên mô hình ML đã huấn luyện (Random Forest)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any
import numpy as np

from src.common.config import resolve_path
from src.fall_detection.feature_extractor import FallFeatures


def features_to_vector(feats: FallFeatures) -> np.ndarray:
    """Chuyển `FallFeatures` thành vector 8 chiều chuẩn hóa khớp với lúc huấn luyện."""
    return np.array(
        [
            np.clip(feats.torso_angle / 90.0, 0.0, 1.0),
            np.clip(feats.aspect_ratio / 3.0, 0.0, 1.0),
            np.clip(feats.hip_height_norm, 0.0, 1.0),
            np.clip(feats.vertical_velocity / 3.0, -1.0, 1.0),
            np.clip(feats.angular_velocity / 360.0, 0.0, 1.0),
            np.clip(feats.motion_magnitude * 20.0, 0.0, 1.0),
            np.clip(feats.mean_confidence, 0.0, 1.0),
            1.0 if feats.valid else 0.0,
        ],
        dtype=np.float32,
    )


def aggregate_sequence(seq: np.ndarray) -> np.ndarray:
    """Biến đổi chuỗi `(T, 8)` thành vector thống kê 40 chiều `(1, 40)`."""
    mean_f = np.mean(seq, axis=0)
    std_f = np.std(seq, axis=0)
    min_f = np.min(seq, axis=0)
    max_f = np.max(seq, axis=0)
    delta_f = seq[-1, :] - seq[0, :]
    return np.concatenate([mean_f, std_f, min_f, max_f, delta_f], axis=0).reshape(1, -1).astype(np.float32)


class FallClassifier:
    """Quản lý buffer chuỗi thời gian theo `track_id` và suy luận bằng `fall_rf.pkl`."""

    def __init__(self, model_path: str | Path, seq_len: int = 15) -> None:
        try:
            import joblib
        except ImportError as exc:
            raise ImportError("Thiếu 'joblib' để tải model Fall Detection.") from exc

        resolved = resolve_path(model_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Không tìm thấy model Fall Detection: {resolved}")

        self.model: Any = joblib.load(resolved)
        self.seq_len = max(2, int(seq_len))
        self._buffers: dict[int, deque[np.ndarray]] = {}

    def update_and_predict(self, track_id: int, feats: FallFeatures) -> float | None:
        """Thêm đặc trưng mới của `track_id` vào buffer; trả về xác suất Fall nếu đủ `seq_len` frame."""
        buf = self._buffers.setdefault(track_id, deque(maxlen=self.seq_len))
        buf.append(features_to_vector(feats))
        if len(buf) < self.seq_len:
            return None

        seq = np.stack(buf, axis=0)
        x_agg = aggregate_sequence(seq)
        probs = self.model.predict_proba(x_agg)[0]
        return float(probs[1]) if len(probs) > 1 else float(probs[0])

    def prune_stale_tracks(self, active_ids: set[int]) -> None:
        """Xóa buffer của các track không còn hoạt động."""
        for tid in list(self._buffers.keys()):
            if tid not in active_ids:
                del self._buffers[tid]
