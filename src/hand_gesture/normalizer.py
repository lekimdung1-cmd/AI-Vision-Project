"""Chuẩn hóa 21 hand landmarks để bất biến với vị trí và kích thước bàn tay."""

from __future__ import annotations

import numpy as np


NUM_HAND_LANDMARKS = 21
WRIST_INDEX = 0
MIDDLE_MCP_INDEX = 9


class LandmarkNormalizer:
    """Chuẩn hóa tọa độ 21 điểm khớp bàn tay (MediaPipe Hand Landmarks).

    Quá trình chuẩn hóa gồm 2 bước:
    1. Translation invariance (bất biến vị trí): Dời gốc tọa độ về cổ tay (index 0).
    2. Scale invariance (bất biến tỷ lệ): Chia tọa độ cho độ dài xương tham chiếu
       từ cổ tay (0) đến khớp gốc ngón giữa (9 - MIDDLE_MCP).
    """

    def __init__(
        self,
        origin_index: int = WRIST_INDEX,
        reference_index: int = MIDDLE_MCP_INDEX,
        eps: float = 1e-6,
    ) -> None:
        self.origin_index = origin_index
        self.reference_index = reference_index
        self.eps = eps

    def normalize(self, landmarks: np.ndarray) -> np.ndarray:
        """Chuẩn hóa mảng landmarks có shape (21, 2) hoặc (21, 3).

        Args:
            landmarks: Mảng numpy chứa 21 landmarks.

        Returns:
            Mảng numpy float32 đã chuẩn hóa cùng shape với đầu vào.

        Raises:
            ValueError: Nếu shape không hợp lệ hoặc dữ liệu chứa NaN/Inf.
        """
        arr = np.asarray(landmarks, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != NUM_HAND_LANDMARKS or arr.shape[1] not in (2, 3):
            raise ValueError(
                f"Landmarks phải có shape (21, 2) hoặc (21, 3), nhận được {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Landmarks chứa giá trị NaN hoặc Inf.")

        origin = arr[self.origin_index].copy()
        translated = arr - origin

        ref_vec = translated[self.reference_index, :2]
        scale = float(np.linalg.norm(ref_vec))
        if scale < self.eps:
            max_norm = float(np.max(np.linalg.norm(translated[:, :2], axis=1)))
            scale = max_norm if max_norm >= self.eps else 1.0

        normalized = translated / scale
        return normalized.astype(np.float32)
