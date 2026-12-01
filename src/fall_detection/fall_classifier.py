"""Bộ phân loại Fall Detection dựa trên mô hình ML đã huấn luyện (Random Forest)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any
import numpy as np

from src.common.config import resolve_path
from src.fall_detection.feature_extractor import FallFeatures


def features_to_vector(feats: FallFeatures) -> np.ndarray:
    """Chuyển `FallFeatures` thành vector 10 chiều chuẩn hóa khớp với lúc huấn luyện."""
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
            np.clip(feats.bbox_height_norm, 0.0, 1.0),
            np.clip(feats.torso_y_span, 0.0, 1.0),
        ],
        dtype=np.float32,
    )


def aggregate_sequence(seq: np.ndarray) -> np.ndarray:
    """Biến đổi chuỗi `(T, F)` thành vector thống kê `(1, 5*F)`."""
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


class STGCNFallClassifier:
    """Quản lý buffer chuỗi 17 keypoints theo `track_id` và suy luận bằng `fall_stgcn.pth`."""

    def __init__(
        self,
        model_path: str | Path,
        seq_len: int = 15,
        min_confidence: float = 0.3,
        device: str = "auto",
    ) -> None:
        import torch
        from src.fall_detection.stgcn import FallSTGCN, normalize_skeleton_sequence

        resolved = resolve_path(model_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Không tìm thấy model ST-GCN: {resolved}")

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(resolved, map_location=self.device, weights_only=True)
        in_channels = int(ckpt.get("in_channels", 5))
        self.model = FallSTGCN(in_channels=in_channels, dropout=0.0).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.seq_len = max(2, int(seq_len))
        self.min_confidence = float(min_confidence)
        self._normalize_fn = normalize_skeleton_sequence
        self._kp_buffers: dict[int, deque[np.ndarray]] = {}
        self._box_buffers: dict[int, deque[np.ndarray]] = {}

    def update_and_predict(
        self, track_id: int, keypoints: np.ndarray, bbox: list[float] | np.ndarray
    ) -> float | None:
        """Thêm `(17, 3)` keypoints + bbox `[x1,y1,x2,y2]` vào buffer; trả xác suất Fall."""
        import torch

        kp_buf = self._kp_buffers.setdefault(track_id, deque(maxlen=self.seq_len))
        box_buf = self._box_buffers.setdefault(track_id, deque(maxlen=self.seq_len))
        kp_buf.append(np.asarray(keypoints, dtype=np.float32))
        box_buf.append(np.asarray(bbox, dtype=np.float32))
        if len(kp_buf) < self.seq_len:
            return None

        skel = self._normalize_fn(
            np.stack(kp_buf, axis=0),
            np.stack(box_buf, axis=0),
            min_confidence=self.min_confidence,
        )
        with torch.no_grad():
            tensor = torch.from_numpy(skel).unsqueeze(0).to(self.device)
            return float(torch.sigmoid(self.model(tensor)).item())

    def prune_stale_tracks(self, active_ids: set[int]) -> None:
        """Xóa buffer keypoints và bbox của các track không còn hoạt động."""
        for buf in (self._kp_buffers, self._box_buffers):
            for tid in list(buf.keys()):
                if tid not in active_ids:
                    del buf[tid]


class EnsembleFallClassifier:
    """Kết hợp xác suất từ Random Forest (40 đặc trưng) và ST-GCN (đồ thị 17 khớp)."""

    def __init__(
        self,
        rf_path: str | Path,
        stgcn_path: str | Path,
        seq_len: int = 15,
        min_confidence: float = 0.3,
        device: str = "auto",
        w_rf: float = 0.5,
    ) -> None:
        self.rf = FallClassifier(rf_path, seq_len=seq_len)
        self.stgcn = STGCNFallClassifier(
            stgcn_path, seq_len=seq_len, min_confidence=min_confidence, device=device
        )
        self.w_rf = float(np.clip(w_rf, 0.0, 1.0))

    def update_and_predict(
        self,
        track_id: int,
        feats: FallFeatures,
        keypoints: np.ndarray,
        bbox: list[float] | np.ndarray,
    ) -> float | None:
        p_rf = self.rf.update_and_predict(track_id, feats)
        p_stgcn = self.stgcn.update_and_predict(track_id, keypoints, bbox)
        if p_rf is None or p_stgcn is None:
            return p_rf if p_rf is not None else p_stgcn
        return float(self.w_rf * p_rf + (1.0 - self.w_rf) * p_stgcn)

    def prune_stale_tracks(self, active_ids: set[int]) -> None:
        """Xóa buffer của các track đã biến mất ở cả RF và ST-GCN."""
        self.rf.prune_stale_tracks(active_ids)
        self.stgcn.prune_stale_tracks(active_ids)
