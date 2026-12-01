"""Finite State Machine (FSM) xác nhận sự kiện té ngã theo thời gian."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class FallState(str, Enum):
    """Các trạng thái theo dõi té ngã cho từng person track_id."""

    NORMAL = "NORMAL"
    POSSIBLE_FALL = "POSSIBLE_FALL"
    FALL_CONFIRMED = "FALL_CONFIRMED"
    RECOVERING = "RECOVERING"


@dataclass
class TrackStateRecord:
    """Lưu trạng thái và bộ đếm thời gian cho một người (track_id)."""

    state: FallState = FallState.NORMAL
    possible_fall_frames: int = 0
    confirm_frames: int = 0
    possible_fall_start_time: float | None = None
    recovery_start_time: float | None = None
    last_seen_time: float = 0.0
    last_score: float = 0.0


class FallStateMachine:
    """State Machine kiểm soát chuyển trạng thái để giảm False Positives.

    Nguyên tắc:
    - Không xác nhận FALL_CONFIRMED dựa trên 1 frame đơn lẻ.
    - Phải vượt ngưỡng `possible_fall_threshold` trong `possible_fall_min_frames` frame
      để vào `POSSIBLE_FALL`, và duy trì >= `fall_confirm_dwell_time` giây
      với score >= `fall_confirm_threshold` mới xác nhận `FALL_CONFIRMED`.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        sm_cfg = (config or {}).get("state_machine", {})
        self.possible_fall_threshold = float(sm_cfg.get("possible_fall_threshold", 0.50))
        self.possible_fall_min_frames = int(sm_cfg.get("possible_fall_min_frames", 3))
        self.fall_confirm_threshold = float(sm_cfg.get("fall_confirm_threshold", 0.70))
        self.fall_confirm_min_frames = int(sm_cfg.get("fall_confirm_min_frames", 1))
        self.fall_confirm_dwell_time = float(sm_cfg.get("fall_confirm_dwell_time", 1.0))
        self.false_alarm_threshold = float(sm_cfg.get("false_alarm_threshold", 0.30))
        self.recovery_time_threshold = float(sm_cfg.get("recovery_time_threshold", 3.0))

        self._tracks: dict[int, TrackStateRecord] = {}

    def get_state(self, track_id: int) -> FallState:
        """Lấy trạng thái hiện tại của một `track_id`."""
        record = self._tracks.get(track_id)
        return record.state if record is not None else FallState.NORMAL

    def update(
        self,
        track_id: int,
        fused_score: float,
        timestamp: float,
        has_fall_motion: bool = True,
    ) -> FallState:
        """Cập nhật trạng thái cho `track_id` dựa trên `fused_score` tại `timestamp` (giây).

        Args:
            has_fall_motion: True nếu có dấu hiệu chuyển động rơi/gập góc gần đây.
                Nếu False (ví dụ người đã nằm yên từ trước), không chuyển từ NORMAL sang POSSIBLE_FALL.
        """
        record = self._tracks.setdefault(track_id, TrackStateRecord(last_seen_time=timestamp))
        record.last_seen_time = timestamp
        record.last_score = fused_score

        if record.state == FallState.NORMAL:
            if fused_score >= self.possible_fall_threshold and has_fall_motion:
                record.possible_fall_frames += 1
                if fused_score >= self.fall_confirm_threshold:
                    record.confirm_frames += 1
                if record.possible_fall_start_time is None:
                    record.possible_fall_start_time = timestamp
                if record.possible_fall_frames >= self.possible_fall_min_frames:
                    record.state = FallState.POSSIBLE_FALL
            else:
                record.possible_fall_frames = 0
                record.confirm_frames = 0
                record.possible_fall_start_time = None

        elif record.state == FallState.POSSIBLE_FALL:
            if fused_score < self.false_alarm_threshold:
                record.state = FallState.NORMAL
                record.possible_fall_frames = 0
                record.confirm_frames = 0
                record.possible_fall_start_time = None
            elif fused_score >= self.fall_confirm_threshold:
                record.confirm_frames += 1
                start_t = (
                    record.possible_fall_start_time
                    if record.possible_fall_start_time is not None
                    else timestamp
                )
                if (
                    (timestamp - start_t) >= self.fall_confirm_dwell_time
                    and record.confirm_frames >= self.fall_confirm_min_frames
                ):
                    record.state = FallState.FALL_CONFIRMED

        elif record.state == FallState.FALL_CONFIRMED:
            if fused_score < self.possible_fall_threshold:
                record.state = FallState.RECOVERING
                record.recovery_start_time = timestamp

        elif record.state == FallState.RECOVERING:
            if fused_score >= self.fall_confirm_threshold:
                record.state = FallState.FALL_CONFIRMED
                record.recovery_start_time = None
            elif fused_score < self.false_alarm_threshold:
                rec_start = (
                    record.recovery_start_time
                    if record.recovery_start_time is not None
                    else timestamp
                )
                if (timestamp - rec_start) >= self.recovery_time_threshold:
                    record.state = FallState.NORMAL
                    record.possible_fall_frames = 0
                    record.confirm_frames = 0
                    record.possible_fall_start_time = None
                    record.recovery_start_time = None

        return record.state

    def prune_stale_tracks(self, current_time: float, max_idle_seconds: float = 10.0) -> int:
        """Xóa các track đã biến mất quá lâu để tránh rò rỉ bộ nhớ."""
        stale_ids = [
            tid
            for tid, rec in self._tracks.items()
            if (current_time - rec.last_seen_time) > max_idle_seconds
        ]
        for tid in stale_ids:
            del self._tracks[tid]
        return len(stale_ids)
