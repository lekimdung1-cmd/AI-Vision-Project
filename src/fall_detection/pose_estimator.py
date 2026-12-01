"""Wrapper cho Ultralytics YOLO Pose kết hợp Person Tracking (BoT-SORT / ByteTrack)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class TrackIdStabilizer:
    """Giữ liên tục track_id khi tracker nhảy ID lúc người ngã hoặc che khuất ngắn."""

    def __init__(
        self,
        max_lost_frames: int = 150,
        min_iou: float = 0.05,
        max_center_dist_ratio: float = 1.2,
    ) -> None:
        self.max_lost_frames = max(1, int(max_lost_frames))
        self.min_iou = float(min_iou)
        self.max_center_dist_ratio = float(max_center_dist_ratio)
        self._alias: dict[int, int] = {}
        self._tracks: dict[int, tuple[list[float], int]] = {}
        self._next_id = 1

    def reset(self) -> None:
        self._alias.clear()
        self._tracks.clear()
        self._next_id = 1

    def stabilize(self, persons: list[TrackedPerson], frame_idx: int) -> list[TrackedPerson]:
        stale_sids = [
            sid for sid, (_, seen) in self._tracks.items() if (frame_idx - seen) > self.max_lost_frames
        ]
        for sid in stale_sids:
            del self._tracks[sid]
        if stale_sids:
            stale_set = set(stale_sids)
            self._alias = {raw: sid for raw, sid in self._alias.items() if sid not in stale_set}

        used_sids: set[int] = set()
        resolved: list[int | None] = [None] * len(persons)
        for idx, p in enumerate(persons):
            cand = self._alias.get(p.track_id)
            if cand is not None and cand not in used_sids:
                resolved[idx] = cand
                used_sids.add(cand)

        for idx, p in enumerate(persons):
            if resolved[idx] is not None:
                continue
            best_sid = self._match_lost_track(p.bbox, used_sids)
            if best_sid is None:
                best_sid = p.track_id if p.track_id not in used_sids and p.track_id not in self._tracks else self._next_id
                while best_sid in used_sids or best_sid in self._tracks:
                    self._next_id += 1
                    best_sid = self._next_id
            self._next_id = max(self._next_id, best_sid + 1)
            self._alias[p.track_id] = best_sid
            resolved[idx] = best_sid
            used_sids.add(best_sid)

        out: list[TrackedPerson] = []
        for idx, p in enumerate(persons):
            sid = resolved[idx]
            assert sid is not None
            self._tracks[sid] = (list(p.bbox), frame_idx)
            out.append(
                TrackedPerson(
                    track_id=sid,
                    bbox=p.bbox,
                    keypoints=p.keypoints,
                    confidence=p.confidence,
                )
            )
        return out

    def _match_lost_track(self, bbox: list[float], used_sids: set[int]) -> int | None:
        cx, cy = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
        w, h = max(0.0, bbox[2] - bbox[0]), max(0.0, bbox[3] - bbox[1])
        best_sid: int | None = None
        best_score = -1e9
        for sid, (prev_box, _) in self._tracks.items():
            if sid in used_sids:
                continue
            px, py = 0.5 * (prev_box[0] + prev_box[2]), 0.5 * (prev_box[1] + prev_box[3])
            pw, ph = max(0.0, prev_box[2] - prev_box[0]), max(0.0, prev_box[3] - prev_box[1])
            scale = max(w, h, pw, ph, 1.0)
            dist_ratio = math.hypot(cx - px, cy - py) / scale
            iou = _bbox_iou(bbox, prev_box)
            if iou < self.min_iou and dist_ratio > self.max_center_dist_ratio:
                continue
            score = iou - 0.5 * dist_ratio
            if score > best_score:
                best_score = score
                best_sid = sid
        return best_sid


@dataclass(frozen=True)
class TrackedPerson:
    """Thông tin một người được phát hiện và theo dõi qua frame."""

    track_id: int
    bbox: list[float]       # [x1, y1, x2, y2]
    keypoints: np.ndarray   # Shape (17, 3): x, y, confidence
    confidence: float


class PoseEstimator:
    """Đóng gói YOLO Pose + Tracker (mặc định BoT-SORT) với lazy-import."""

    def __init__(
        self,
        model_path: str | Path = "yolo11n-pose.pt",
        confidence: float = 0.5,
        iou: float = 0.45,
        tracker: str = "botsort.yaml",
        device: str = "auto",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Thiếu 'ultralytics'. Hãy cài đặt 'ultralytics>=8.1.0' trong môi trường chạy."
            ) from exc

        self.device = self._resolve_device(device)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.tracker = tracker
        self._model = YOLO(str(model_path))
        self._stabilizer = TrackIdStabilizer()
        self._frame_idx = 0

    def reset_tracker(self) -> None:
        """Reset trạng thái tracker và ID stabilizer khi bắt đầu video mới."""
        predictor = getattr(self._model, "predictor", None)
        trackers = getattr(predictor, "trackers", None)
        if trackers:
            for tr in trackers:
                if hasattr(tr, "reset"):
                    tr.reset()
        self._stabilizer.reset()
        self._frame_idx = 0

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Tự động chọn CUDA nếu khả dụng, ngược lại fallback về CPU."""
        if device != "auto":
            return device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def track(self, bgr_frame: np.ndarray) -> list[TrackedPerson]:
        """Chạy YOLO Pose tracking trên 1 frame BGR và trả về danh sách `TrackedPerson`."""
        self._frame_idx += 1
        results = self._model.track(
            source=bgr_frame,
            persist=True,
            tracker=self.tracker,
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return []

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        track_ids = (
            res.boxes.id.int().cpu().numpy()
            if res.boxes.id is not None
            else np.arange(len(boxes_xyxy))
        )
        kps_data = res.keypoints.data.cpu().numpy()  # (N, 17, 3)

        persons: list[TrackedPerson] = []
        for idx in range(len(boxes_xyxy)):
            persons.append(
                TrackedPerson(
                    track_id=int(track_ids[idx]),
                    bbox=[float(v) for v in boxes_xyxy[idx]],
                    keypoints=np.asarray(kps_data[idx], dtype=np.float32),
                    confidence=float(confs[idx]),
                )
            )
        return self._stabilizer.stabilize(persons, self._frame_idx)
