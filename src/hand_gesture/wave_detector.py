"""Phát hiện vẫy tay cầu cứu (vẫy qua lại như chào hoặc vẫy lên xuống >= 3 lần) từ 17 COCO keypoints.

Ưu điểm so với giữ tay tĩnh OPEN_PALM:
- Giảm mạnh báo nhầm khi người chỉ giơ tay nói chuyện, chống cằm hay để tay mở bình thường.
- Hoạt động ổn định từ 1 m đến 6–8 m vì chỉ dựa vào cổ tay/vai/hông của YOLO Pose (không cần thấy rõ ngón tay).
- Tốn ít CPU hơn trên máy chủ không GPU.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np

L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12


def count_swings(values: Sequence[float], min_swing: float = 0.20) -> tuple[int, float]:
    """Đếm số lần đổi chiều dao động thực sự (mỗi nhịp lệch >= `min_swing`) và biên độ tổng."""
    if len(values) < 4:
        return 0, 0.0
    amp = float(max(values) - min(values))
    if amp < min_swing:
        return 0, amp

    direction = 0  # +1 đang tăng, -1 đang giảm
    ext = float(values[0])
    reversals = 0
    for v in values[1:]:
        vf = float(v)
        if direction == 0:
            if vf - ext >= min_swing:
                direction = 1
                ext = vf
            elif ext - vf >= min_swing:
                direction = -1
                ext = vf
        elif direction == 1:
            if vf > ext:
                ext = vf
            elif ext - vf >= min_swing:
                reversals += 1
                direction = -1
                ext = vf
        else:
            if vf < ext:
                ext = vf
            elif vf - ext >= min_swing:
                reversals += 1
                direction = 1
                ext = vf
    return reversals, amp


@dataclass(frozen=True)
class WaveStatus:
    """Trạng thái vẫy tay cầu cứu của một người tại frame hiện tại."""

    triggered: bool
    swings: int
    required_swings: int
    hand: str  # "left" | "right" | "none"
    axis: str  # "horizontal" | "vertical" | "none"
    amplitude: float
    confidence: float


class WaveHelpDetector:
    """Theo dõi cổ tay trái/phải của từng `track_id` để phát hiện vẫy tay cầu cứu (>= 3 nhịp)."""

    def __init__(
        self,
        window_seconds: float = 3.0,
        min_swings: int = 3,
        min_swing_ratio: float = 0.20,
        min_amplitude: float = 0.35,
        raise_margin: float = 0.15,
        min_raised_fraction: float = 0.60,
        min_keypoint_confidence: float = 0.30,
    ) -> None:
        self.window_seconds = float(window_seconds)
        self.min_swings = max(2, int(min_swings))
        self.min_swing_ratio = float(min_swing_ratio)
        self.min_amplitude = float(min_amplitude)
        self.raise_margin = float(raise_margin)
        self.min_raised_fraction = float(min_raised_fraction)
        self.min_kp_conf = float(min_keypoint_confidence)
        # track_id -> {"left": deque[(t, rel_x, rel_y, raised, conf)], "right": ...}
        self._hist: dict[int, dict[str, deque[tuple[float, float, float, bool, float]]]] = {}
        self._last_seen: dict[int, float] = {}

    def _body_ref(
        self, keypoints: np.ndarray, bbox: Sequence[float]
    ) -> tuple[float, float, float, float, float] | None:
        """Tính tâm vai (sx, sy), chiều dài thân `torso_len`, và y vai trái/phải."""
        kp = np.asarray(keypoints, dtype=np.float32)
        l_ok = kp[L_SHOULDER, 2] >= self.min_kp_conf
        r_ok = kp[R_SHOULDER, 2] >= self.min_kp_conf
        if not (l_ok or r_ok):
            return None

        if l_ok and r_ok:
            sx = 0.5 * float(kp[L_SHOULDER, 0] + kp[R_SHOULDER, 0])
            sy = 0.5 * float(kp[L_SHOULDER, 1] + kp[R_SHOULDER, 1])
            l_sy, r_sy = float(kp[L_SHOULDER, 1]), float(kp[R_SHOULDER, 1])
            sho_w = math.hypot(
                float(kp[L_SHOULDER, 0] - kp[R_SHOULDER, 0]),
                float(kp[L_SHOULDER, 1] - kp[R_SHOULDER, 1]),
            )
        elif l_ok:
            sx, sy = float(kp[L_SHOULDER, 0]), float(kp[L_SHOULDER, 1])
            l_sy = r_sy = sy
            sho_w = 0.0
        else:
            sx, sy = float(kp[R_SHOULDER, 0]), float(kp[R_SHOULDER, 1])
            l_sy = r_sy = sy
            sho_w = 0.0

        # Ưu tiên khoảng cách vai->hông; fallback bề rộng vai hoặc chiều cao bbox khi ngồi gần cam
        lh_ok = kp[L_HIP, 2] >= self.min_kp_conf
        rh_ok = kp[R_HIP, 2] >= self.min_kp_conf
        box_h = max(1.0, float(bbox[3]) - float(bbox[1]))
        if lh_ok and rh_ok:
            hx = 0.5 * float(kp[L_HIP, 0] + kp[R_HIP, 0])
            hy = 0.5 * float(kp[L_HIP, 1] + kp[R_HIP, 1])
            torso = math.hypot(hx - sx, hy - sy)
        elif lh_ok:
            torso = math.hypot(float(kp[L_HIP, 0]) - sx, float(kp[L_HIP, 1]) - sy)
        elif rh_ok:
            torso = math.hypot(float(kp[R_HIP, 0]) - sx, float(kp[R_HIP, 1]) - sy)
        elif sho_w >= 15.0:
            torso = sho_w * 1.4
        else:
            torso = box_h * 0.35

        torso = max(torso, sho_w * 0.9, box_h * 0.22, 15.0)
        return sx, sy, torso, l_sy, r_sy

    def update(
        self,
        track_id: int,
        keypoints: np.ndarray,
        bbox: Sequence[float],
        timestamp: float,
    ) -> WaveStatus:
        """Cập nhật 1 frame cho `track_id` và kiểm tra xem có vẫy tay cầu cứu >= `min_swings` không."""
        self._last_seen[track_id] = timestamp
        ref = self._body_ref(keypoints, bbox)
        if ref is None:
            return WaveStatus(False, 0, self.min_swings, "none", "none", 0.0, 0.0)

        sx, sy, torso, l_sy, r_sy = ref
        kp = np.asarray(keypoints, dtype=np.float32)
        hands_hist = self._hist.setdefault(track_id, {"left": deque(), "right": deque()})

        best = WaveStatus(False, 0, self.min_swings, "none", "none", 0.0, 0.0)
        for name, w_idx, sho_y in (("left", L_WRIST, l_sy), ("right", R_WRIST, r_sy)):
            buf = hands_hist[name]
            while buf and (timestamp - buf[0][0]) > self.window_seconds:
                buf.popleft()

            w_conf = float(kp[w_idx, 2])
            if w_conf >= self.min_kp_conf:
                wx, wy = float(kp[w_idx, 0]), float(kp[w_idx, 1])
                rel_x = (wx - sx) / torso
                rel_y = (sy - wy) / torso  # dương khi cổ tay cao hơn vai
                # Tay phải giơ lên ít nhất ngang vùng vai/ngực trên (loại trừ đánh tay khi đi bộ)
                raised = wy <= (sho_y + self.raise_margin * torso)
                buf.append((timestamp, rel_x, rel_y, raised, w_conf))

            if len(buf) < 4:
                continue

            raised_frac = sum(1 for item in buf if item[3]) / float(len(buf))
            if raised_frac < self.min_raised_fraction:
                continue

            xs = [item[1] for item in buf if item[3]]
            ys = [item[2] for item in buf if item[3]]
            sw_x, amp_x = count_swings(xs, self.min_swing_ratio)
            sw_y, amp_y = count_swings(ys, self.min_swing_ratio)

            if sw_x >= sw_y:
                sw, amp, axis = sw_x, amp_x, "horizontal"
            else:
                sw, amp, axis = sw_y, amp_y, "vertical"

            mean_conf = float(sum(item[4] for item in buf if item[3]) / max(len(xs), 1))
            triggered = sw >= self.min_swings and amp >= self.min_amplitude
            score = min(0.99, 0.55 + 0.10 * min(sw, 4) + 0.15 * mean_conf) if triggered else mean_conf
            cand = WaveStatus(
                triggered=triggered,
                swings=sw,
                required_swings=self.min_swings,
                hand=name,
                axis=axis,
                amplitude=round(amp, 3),
                confidence=round(score, 3),
            )
            if cand.triggered and not best.triggered:
                best = cand
            elif cand.triggered == best.triggered and cand.swings > best.swings:
                best = cand

        if best.triggered and best.hand in hands_hist:
            # Xóa lịch sử tay vừa kích hoạt để tránh bắn liên tiếp ở frame kế tiếp
            hands_hist[best.hand].clear()
        return best

    def prune_stale_tracks(self, current_time: float, max_idle_seconds: float = 10.0) -> None:
        stale = [tid for tid, ts in self._last_seen.items() if (current_time - ts) > max_idle_seconds]
        for tid in stale:
            self._last_seen.pop(tid, None)
            self._hist.pop(tid, None)
