"""Bộ phân loại cử chỉ bàn tay và bộ làm mượt theo thời gian (Temporal Smoother)."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np

from src.common.config import resolve_path


@dataclass(frozen=True)
class GesturePrediction:
    """Kết quả dự đoán cử chỉ bàn tay."""

    label: str
    confidence: float
    is_unknown: bool


class TemporalSmoother:
    """Làm mượt kết quả dự đoán qua cửa sổ N frame để giảm nhấp nháy."""

    def __init__(self, window_size: int = 5) -> None:
        self.window_size = max(1, int(window_size))
        self._history: deque[str] = deque(maxlen=self.window_size)

    def update(self, label: str) -> str:
        """Thêm nhãn mới vào cửa sổ và trả về nhãn chiếm đa số."""
        self._history.append(label)
        most_common_label, _ = Counter(self._history).most_common(1)[0]
        return most_common_label

    def reset(self) -> None:
        """Xóa lịch sử khi mất phát hiện bàn tay."""
        self._history.clear()


class GestureClassifier:
    """Wrapper inference cho model Random Forest hoặc MLP đã huấn luyện."""

    def __init__(
        self,
        model_path: str | Path,
        label_encoder_path: str | Path,
        scaler_path: str | Path | None = None,
        confidence_threshold: float = 0.70,
        unknown_label: str = "UNKNOWN",
        smoothing_window: int = 5,
    ) -> None:
        try:
            import joblib
        except ImportError as exc:
            raise ImportError("Thiếu 'joblib' để tải model Hand Gesture.") from exc

        resolved_model = resolve_path(model_path)
        resolved_encoder = resolve_path(label_encoder_path)
        if not resolved_model.exists():
            raise FileNotFoundError(f"Không tìm thấy model gesture: {resolved_model}")
        if not resolved_encoder.exists():
            raise FileNotFoundError(f"Không tìm thấy label encoder: {resolved_encoder}")

        self.model: Any = joblib.load(resolved_model)
        self.label_encoder: Any = joblib.load(resolved_encoder)
        self.scaler: Any = None
        if scaler_path is not None:
            resolved_scaler = resolve_path(scaler_path)
            if resolved_scaler.exists():
                self.scaler = joblib.load(resolved_scaler)

        self.confidence_threshold = float(confidence_threshold)
        self.unknown_label = unknown_label
        self.smoother = TemporalSmoother(window_size=smoothing_window)

    def predict(self, feature_vector: np.ndarray, apply_smoothing: bool = True) -> GesturePrediction:
        """Dự đoán cử chỉ từ vector 78 đặc trưng."""
        x = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
        if self.scaler is not None:
            x = self.scaler.transform(x)

        probs = self.model.predict_proba(x)[0]
        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])

        if confidence < self.confidence_threshold:
            raw_label = self.unknown_label
            is_unknown = True
        else:
            raw_label = str(self.label_encoder.inverse_transform([best_idx])[0])
            is_unknown = raw_label == self.unknown_label

        final_label = self.smoother.update(raw_label) if apply_smoothing else raw_label
        return GesturePrediction(
            label=final_label,
            confidence=confidence,
            is_unknown=(final_label == self.unknown_label) or is_unknown,
        )


class EmergencyGestureMonitor:
    """Theo dõi cử chỉ gọi khẩn cấp khi người dùng giữ cử chỉ liên tục đủ N giây."""

    def __init__(
        self,
        emergency_labels: tuple[str, ...] | list[str] = ("OPEN_PALM",),
        hold_seconds: float = 1.5,
        min_confidence: float = 0.75,
        max_gap_seconds: float = 0.0,
    ) -> None:
        self.emergency_labels = set(emergency_labels)
        self.hold_seconds = float(hold_seconds)
        self.min_confidence = float(min_confidence)
        self.max_gap_seconds = max(0.0, float(max_gap_seconds))
        self._hold_start: dict[int, float] = {}
        self._last_valid: dict[int, float] = {}

    def update(
        self,
        hand_index: int,
        label: str,
        confidence: float,
        timestamp_sec: float,
    ) -> tuple[bool, float]:
        """Cập nhật trạng thái giữ cử chỉ khẩn cấp.

        Returns:
            `(triggered, held_duration_sec)` — `triggered=True` khi giữ đủ `hold_seconds`.
        """
        if label in self.emergency_labels and confidence >= self.min_confidence:
            if hand_index not in self._hold_start:
                self._hold_start[hand_index] = timestamp_sec
            self._last_valid[hand_index] = timestamp_sec
            held = max(0.0, timestamp_sec - self._hold_start[hand_index])
            return held >= self.hold_seconds, held

        # Chịu đựng 1-2 frame chớp/tụt confidence (UNKNOWN hoặc thấp hơn ngưỡng) trong giới hạn max_gap_seconds
        if (
            hand_index in self._hold_start
            and self.max_gap_seconds > 0.0
            and (label in self.emergency_labels or label == "UNKNOWN")
            and (timestamp_sec - self._last_valid.get(hand_index, -1e9)) <= self.max_gap_seconds
        ):
            held = max(0.0, timestamp_sec - self._hold_start[hand_index])
            return False, held

        self._hold_start.pop(hand_index, None)
        self._last_valid.pop(hand_index, None)
        return False, 0.0

    def reset(self, hand_index: int | None = None) -> None:
        if hand_index is None:
            self._hold_start.clear()
            self._last_valid.clear()
        else:
            self._hold_start.pop(hand_index, None)
            self._last_valid.pop(hand_index, None)
