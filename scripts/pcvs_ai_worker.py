"""PCVS AI Worker tích hợp mô hình mới (Ensemble RF+ST-GCN Fall Detection + Google GestureRecognizer).

Tương thích 100% giao thức server `pcvs-demo` (http://127.0.0.1:8882):
  - GET  /api/ai/cameras
  - GET  /api/cameras/<code>/stream  (MJPEG)
  - POST /api/ai/fall                (kind="fall" | "wave")
  - POST /api/ai/heartbeat

Hỗ trợ đầy đủ cấu hình từ giao diện web `fallen-alert.vanvatso.vn`:
  enabled, cooldownSeconds, waveEnabled, waveCooldownSeconds, zones (BED / IGNORE).
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
import zlib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.video_source import resize_preserve_aspect
from src.common.config import load_config, resolve_path
from src.fall_detection.fall_classifier import EnsembleFallClassifier, FallClassifier, STGCNFallClassifier
from src.fall_detection.feature_extractor import (
    FallFeatureExtractor,
    FallFeatures,
    has_recent_fall_motion,
)
from src.fall_detection.geometric_scorer import GeometricScorer
from src.fall_detection.pose_estimator import TrackedPerson, _bbox_iou
from src.fall_detection.state_machine import FallState, FallStateMachine
from src.hand_gesture.gesture_classifier import EmergencyGestureMonitor, TemporalSmoother
from src.hand_gesture.hand_landmarker import GestureRecognizerWrapper
from src.hand_gesture.roi import detect_hands_with_rois
from src.hand_gesture.wave_detector import WaveHelpDetector

log = logging.getLogger("pcvs_ai_new")


# ───────────────────────── Helpers vùng BED / IGNORE & Tracking ─────────────────────────


def point_in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    """Kiểm tra điểm (x, y) có nằm trong đa giác chuẩn hóa [0..1] hay không (ray casting)."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _extract_poly(zone: dict[str, Any]) -> list[tuple[float, float]]:
    pts = zone.get("points") or zone.get("polygon") or []
    out: list[tuple[float, float]] = []
    for pt in pts:
        if isinstance(pt, dict) and "x" in pt and "y" in pt:
            out.append((float(pt["x"]), float(pt["y"])))
        elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
            out.append((float(pt[0]), float(pt[1])))
    return out


def in_zone(nx: float, ny: float, zones: list[dict[str, Any]], zone_type: str) -> bool:
    """Trả về True nếu điểm chuẩn hóa (nx, ny) nằm trong bất kỳ vùng nào có kiểu `zone_type`."""
    target = zone_type.upper()
    for z in zones or []:
        ztype = str(z.get("type") or z.get("kind") or "").upper()
        if ztype != target:
            continue
        if point_in_poly(nx, ny, _extract_poly(z)):
            return True
    return False


class SpatialPersonTracker:
    """Gán `track_id` ổn định theo vị trí bbox cho từng camera độc lập (không cần BoT-SORT theo phiên)."""

    def __init__(self, max_lost_sec: float = 3.0) -> None:
        self.max_lost_sec = float(max_lost_sec)
        self._tracks: dict[int, tuple[list[float], float]] = {}
        self._next_id = 1

    def update(self, raw_detections: list[tuple[list[float], np.ndarray, float]], now: float) -> list[TrackedPerson]:
        for tid in [k for k, (_, ts) in self._tracks.items() if (now - ts) > self.max_lost_sec]:
            del self._tracks[tid]

        used: set[int] = set()
        out: list[TrackedPerson] = []
        for bbox, kps, conf in raw_detections:
            cx, cy = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
            w, h = max(1.0, bbox[2] - bbox[0]), max(1.0, bbox[3] - bbox[1])
            best_tid: int | None = None
            best_score = -1e9
            for tid, (pbox, _) in self._tracks.items():
                if tid in used:
                    continue
                px, py = 0.5 * (pbox[0] + pbox[2]), 0.5 * (pbox[1] + pbox[3])
                pw, ph = max(1.0, pbox[2] - pbox[0]), max(1.0, pbox[3] - pbox[1])
                scale = max(w, h, pw, ph, 1.0)
                dist_ratio = math.hypot(cx - px, cy - py) / scale
                iou = _bbox_iou(bbox, pbox)
                if iou < 0.05 and dist_ratio > 1.2:
                    continue
                score = iou - 0.5 * dist_ratio
                if score > best_score:
                    best_score = score
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1
            used.add(best_tid)
            self._tracks[best_tid] = (list(bbox), now)
            out.append(TrackedPerson(track_id=best_tid, bbox=bbox, keypoints=kps, confidence=conf))
        return out


@dataclass
class PcvsAlert:
    """Định dạng cảnh báo khớp 100% với `POST /api/ai/fall` của `pcvs-demo/server.py`."""

    confidence: float
    severity: str
    inactive_seconds: float
    reason: str
    features: dict[str, Any] = field(default_factory=dict)

    def to_payload(self, camera_code: str) -> dict[str, Any]:
        return {
            "cameraCode": camera_code,
            "confidence": round(float(self.confidence), 4),
            "severity": self.severity,
            "inactiveSeconds": round(float(self.inactive_seconds), 2),
            "features": self.features,
            "kind": str(self.features.get("kind", "fall")),
        }


# ───────────────────────── Shared AI Models ─────────────────────────


class SharedModels:
    """Nạp 1 lần các model AI (YOLO Pose, Ensemble RF+ST-GCN, Google GestureRecognizer) dùng chung cho mọi camera."""

    def __init__(
        self,
        fall_cfg: dict[str, Any],
        gesture_cfg: dict[str, Any],
        yolo_path: str | None = None,
        device: str = "auto",
    ) -> None:
        from ultralytics import YOLO
        import torch

        self.fall_cfg = fall_cfg
        self.gesture_cfg = gesture_cfg
        pose_cfg = fall_cfg.get("pose", {})
        kp_cfg = fall_cfg.get("keypoints", {})
        self.min_kp_conf = float(kp_cfg.get("min_confidence", 0.3))
        self.pose_conf = float(pose_cfg.get("confidence", 0.20))
        self.pose_iou = float(pose_cfg.get("iou", 0.45))

        if device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        model_file = yolo_path or str(pose_cfg.get("model", "yolo11n-pose.pt"))
        self.yolo = YOLO(model_file)
        # Khởi động nóng model
        self.yolo.predict(np.zeros((480, 640, 3), dtype=np.uint8), conf=self.pose_conf, device=self.device, verbose=False)

        self.extractor = FallFeatureExtractor(min_keypoint_confidence=self.min_kp_conf)
        self.scorer = GeometricScorer(fall_cfg)
        self.fall_clf = self._load_fall_classifier(fall_cfg, self.min_kp_conf, self.device)

        em_cfg = gesture_cfg.get("emergency", {})
        self.emergency_mode = str(em_cfg.get("mode", "wave")).lower()
        if self.emergency_mode == "wave":
            self.gesture_recognizer = None
            self.roi_cfg = None
            log.info("Cầu cứu bằng tay: chế độ vẫy tay qua lại / lên xuống (>= %d nhịp, YOLO Pose).", int(em_cfg.get("wave_min_swings", 3)))
        else:
            mp_cfg = gesture_cfg.get("mediapipe", {})
            pred_cfg = gesture_cfg.get("prediction", {})
            self.gesture_recognizer = GestureRecognizerWrapper(
                model_path=str(mp_cfg.get("recognizer_model_path", "models/hand_gesture/gesture_recognizer.task")),
                num_hands=int(mp_cfg.get("num_hands", 2)),
                min_detection_confidence=float(mp_cfg.get("min_hand_detection_confidence", 0.35)),
                min_presence_confidence=float(mp_cfg.get("min_hand_presence_confidence", 0.35)),
                min_tracking_confidence=float(mp_cfg.get("min_tracking_confidence", 0.35)),
                min_gesture_score=float(pred_cfg.get("confidence_threshold", 0.45)),
            )
            roi_cfg = gesture_cfg.get("roi", {})
            self.roi_cfg = roi_cfg if bool(roi_cfg.get("enabled", True)) else None

    @staticmethod
    def _load_fall_classifier(fall_cfg: dict[str, Any], min_conf: float, device: str):
        clf_cfg = fall_cfg.get("classifier", {})
        clf_type = str(clf_cfg.get("type", "ensemble"))
        seq_len = int(fall_cfg.get("buffer", {}).get("sequence_length", 15))
        rf_path = resolve_path(str(clf_cfg.get("model_path", "models/fall_detection/fall_rf.pkl")))
        stgcn_path = resolve_path(str(clf_cfg.get("stgcn_path", "models/fall_detection/fall_stgcn.pth")))

        if clf_type == "ensemble" and rf_path.exists() and stgcn_path.exists():
            log.info("Đã nạp Ensemble FallClassifier (RF + ST-GCN).")
            return EnsembleFallClassifier(rf_path, stgcn_path, seq_len=seq_len, min_confidence=min_conf, device=device)
        if clf_type == "stgcn" and stgcn_path.exists():
            return STGCNFallClassifier(stgcn_path, seq_len=seq_len, min_confidence=min_conf, device=device)
        if rf_path.exists():
            return FallClassifier(rf_path, seq_len=seq_len)
        log.warning("Không tìm thấy checkpoint Fall ML, fallback GeometricScorer.")
        return None

    def detect_pose(self, frame_bgr: np.ndarray) -> list[tuple[list[float], np.ndarray, float]]:
        res = self.yolo.predict(
            frame_bgr, conf=self.pose_conf, iou=self.pose_iou, device=self.device, verbose=False
        )[0]
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return []
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        kps = res.keypoints.data.cpu().numpy()
        return [
            ([float(v) for v in b], np.asarray(k, dtype=np.float32), float(s))
            for b, k, s in zip(boxes, kps, scores)
        ]


# ───────────────────────── Per-Camera Engine ─────────────────────────


@dataclass
class _FallTrackHist:
    prev_features: FallFeatures | None = None
    prev_keypoints: np.ndarray | None = None
    prev_hip_y_norm: float | None = None
    prev_timestamp: float = 0.0
    recent: deque[tuple[float, FallFeatures]] = field(default_factory=lambda: deque(maxlen=90))


class PcvsCameraEngine:
    """Trạng thái theo dõi Fall Detection + Emergency Hand Gesture riêng cho từng camera."""

    def __init__(self, cam_index: int, models: SharedModels, settings: dict[str, Any] | None = None) -> None:
        self.cam_index = int(cam_index)
        self.key_offset = self.cam_index * 100_000
        self.models = models
        self.settings: dict[str, Any] = dict(settings or {})

        self.tracker = SpatialPersonTracker(max_lost_sec=3.0)
        self.sm = FallStateMachine(models.fall_cfg)
        self._fall_hist: dict[int, _FallTrackHist] = {}
        self._last_fall_alert: dict[int, float] = {}

        em_cfg = models.gesture_cfg.get("emergency", {})
        smooth_cfg = models.gesture_cfg.get("smoothing", {})
        self._smooth_win = int(smooth_cfg.get("window_size", 3))
        self._hand_grace = float(em_cfg.get("max_gap_seconds", 0.5))
        self.wave_detector = WaveHelpDetector(
            window_seconds=float(em_cfg.get("wave_window_seconds", 3.0)),
            min_swings=int(em_cfg.get("wave_min_swings", 3)),
            min_swing_ratio=float(em_cfg.get("wave_min_swing_ratio", 0.20)),
            min_amplitude=float(em_cfg.get("wave_min_amplitude", 0.35)),
            min_keypoint_confidence=models.min_kp_conf,
        )
        self.em_monitor = EmergencyGestureMonitor(
            emergency_labels=em_cfg.get("labels", ["OPEN_PALM"]),
            hold_seconds=float(em_cfg.get("hold_seconds", 1.5)),
            min_confidence=float(em_cfg.get("min_confidence", 0.45)),
            max_gap_seconds=self._hand_grace,
        )
        self._hand_smoothers: dict[int, TemporalSmoother] = {}
        self._hand_confs: dict[int, deque[float]] = {}
        self._hand_last_seen: dict[int, float] = {}
        self._last_wave_alert: dict[int, float] = {}

    def set_settings(self, settings: dict[str, Any] | None) -> None:
        if settings is not None:
            self.settings = dict(settings)

    def process_frame(self, raw_bgr: np.ndarray, timestamp: float) -> tuple[int, list[PcvsAlert]]:
        """Chạy 1 frame BGR từ camera; trả về `(số_người, danh_sách_cảnh_báo)`."""
        fall_enabled = bool(self.settings.get("enabled", True))
        wave_enabled = bool(self.settings.get("waveEnabled", True))
        if not fall_enabled and not wave_enabled:
            return 0, []

        proc_bgr, raw_or_none = resize_preserve_aspect(raw_bgr, 640, 480)
        src_full = raw_or_none if raw_or_none is not None else proc_bgr
        h, w = proc_bgr.shape[:2]

        raw_dets = self.models.detect_pose(proc_bgr)
        persons = self.tracker.update(raw_dets, timestamp)
        zones = self.settings.get("zones") or []

        # Lọc người nằm trong vùng IGNORE
        active_persons: list[TrackedPerson] = []
        for p in persons:
            cx_n = 0.5 * (p.bbox[0] + p.bbox[2]) / max(w, 1)
            cy_n = 0.5 * (p.bbox[1] + p.bbox[3]) / max(h, 1)
            if in_zone(cx_n, cy_n, zones, "IGNORE"):
                continue
            active_persons.append(p)

        alerts: list[PcvsAlert] = []
        if fall_enabled:
            alerts.extend(self._update_fall(active_persons, (h, w), timestamp, zones))
        if wave_enabled:
            alerts.extend(self._update_gesture(active_persons, proc_bgr, src_full, timestamp))
        return len(active_persons), alerts

    def _update_fall(
        self,
        persons: list[TrackedPerson],
        proc_shape: tuple[int, int],
        timestamp: float,
        zones: list[dict[str, Any]],
    ) -> list[PcvsAlert]:
        h, w = proc_shape
        cooldown = float(self.settings.get("cooldownSeconds", 30.0))
        fusion_cfg = self.models.fall_cfg.get("fusion", {})
        fusion_mode = str(fusion_cfg.get("mode", "ml_priority"))
        w_geo = float(fusion_cfg.get("geometric_weight", 0.0))
        w_ml = float(fusion_cfg.get("ml_weight", 1.0))

        alerts: list[PcvsAlert] = []
        for p in persons:
            hist = self._fall_hist.setdefault(p.track_id, _FallTrackHist(prev_timestamp=timestamp))
            dt = max(timestamp - hist.prev_timestamp, 1.0 / 30.0)
            feats, hip_y = self.models.extractor.extract(
                keypoints=p.keypoints,
                bbox=p.bbox,
                frame_shape=(h, w),
                prev_features=hist.prev_features,
                prev_keypoints=hist.prev_keypoints,
                prev_hip_y_norm=hist.prev_hip_y_norm,
                dt=dt,
            )
            hist.prev_features = feats
            hist.prev_keypoints = p.keypoints
            hist.prev_hip_y_norm = hip_y
            hist.prev_timestamp = timestamp
            hist.recent.append((timestamp, feats))

            # Nếu người nằm trong vùng BED cấu hình trên web -> không tính là té ngã
            cx_n = 0.5 * (p.bbox[0] + p.bbox[2]) / max(w, 1)
            cy_n = 0.5 * (p.bbox[1] + p.bbox[3]) / max(h, 1)
            if in_zone(cx_n, cy_n, zones, "BED"):
                self.sm.update(p.track_id, 0.0, timestamp, has_fall_motion=False)
                continue

            has_motion = has_recent_fall_motion(hist.recent)
            geo_score = self.models.scorer.score(feats)
            ml_prob = None
            clf = self.models.fall_clf
            gkey = self.key_offset + p.track_id
            if clf is not None:
                if hasattr(clf, "rf"):
                    ml_prob = clf.update_and_predict(gkey, feats, p.keypoints, p.bbox)
                elif hasattr(clf, "_kp_buffers"):
                    ml_prob = clf.update_and_predict(gkey, p.keypoints, p.bbox)
                else:
                    ml_prob = clf.update_and_predict(gkey, feats)

            if ml_prob is not None:
                score = float(max(geo_score, ml_prob)) if fusion_mode == "max" else float(
                    np.clip(w_geo * geo_score + w_ml * ml_prob, 0.0, 1.0)
                )
            elif clf is not None:
                score = float(min(geo_score, 0.55))
            else:
                score = geo_score

            state = self.sm.update(p.track_id, score, timestamp, has_fall_motion=has_motion)
            if state == FallState.FALL_CONFIRMED:
                last_t = self._last_fall_alert.get(p.track_id, -1e9)
                if (timestamp - last_t) >= cooldown:
                    self._last_fall_alert[p.track_id] = timestamp
                    alerts.append(
                        PcvsAlert(
                            confidence=score,
                            severity="critical" if score >= 0.75 else "high",
                            inactive_seconds=0.5,
                            reason="ensemble_fall",
                            features={
                                "kind": "fall",
                                "person_id": p.track_id,
                                "ml_probability": round(ml_prob, 3) if ml_prob is not None else None,
                                "geometric_score": round(geo_score, 3),
                                "torso_angle": round(feats.torso_angle, 1),
                                "aspect_ratio": round(feats.aspect_ratio, 2),
                            },
                        )
                    )

        self.sm.prune_stale_tracks(timestamp)
        stale = [tid for tid, h_rec in self._fall_hist.items() if (timestamp - h_rec.prev_timestamp) > 15.0]
        if stale:
            for tid in stale:
                del self._fall_hist[tid]
        return alerts

    def _update_gesture(
        self,
        persons: list[TrackedPerson],
        proc_bgr: np.ndarray,
        raw_bgr: np.ndarray,
        timestamp: float,
    ) -> list[PcvsAlert]:
        cooldown = float(self.settings.get("waveCooldownSeconds", 30.0))
        if self.models.emergency_mode == "wave" or self.models.gesture_recognizer is None:
            alerts: list[PcvsAlert] = []
            for p in persons:
                st = self.wave_detector.update(p.track_id, p.keypoints, p.bbox, timestamp)
                if st.triggered:
                    last_t = self._last_wave_alert.get(p.track_id, -1e9)
                    if (timestamp - last_t) >= cooldown:
                        self._last_wave_alert[p.track_id] = timestamp
                        alerts.append(
                            PcvsAlert(
                                confidence=st.confidence,
                                severity="high",
                                inactive_seconds=0.5,
                                reason="wave_help",
                                features={
                                    "kind": "wave",
                                    "gesture": "WAVE_HELP",
                                    "hand": st.hand,
                                    "axis": st.axis,
                                    "swings": st.swings,
                                    "amplitude": st.amplitude,
                                    "person_id": p.track_id,
                                },
                            )
                        )
            self.wave_detector.prune_stale_tracks(timestamp)
            return alerts

        hands = detect_hands_with_rois(
            self.models.gesture_recognizer,
            raw_bgr,
            proc_bgr.shape[:2],
            persons,
            self.models.roi_cfg,
            fallback_frame=proc_bgr,
        )

        seen_keys = {h.key for h in hands}
        seen_pids = {h.person_id for h in hands}
        for key in list(self._hand_smoothers):
            if key not in seen_keys and (timestamp - self._hand_last_seen.get(key, 0.0)) > self._hand_grace:
                del self._hand_smoothers[key]
                self._hand_confs.pop(key, None)
                self._hand_last_seen.pop(key, None)
        for pid in list(self.em_monitor._hold_start):
            if pid not in seen_pids and (timestamp - self._hand_last_seen.get(pid, 0.0)) > self._hand_grace:
                self.em_monitor.reset(pid)

        per_person_best: dict[int, tuple[str, float, Any]] = {}
        em_labels = self.em_monitor.emergency_labels
        for assigned in hands:
            hand = assigned.detection
            key, pid = assigned.key, assigned.person_id
            self._hand_last_seen[key] = timestamp
            self._hand_last_seen[pid] = timestamp
            raw_label = str(getattr(hand, "gesture_label", "UNKNOWN") or "UNKNOWN")
            raw_conf = float(getattr(hand, "gesture_score", 0.0))

            smoother = self._hand_smoothers.setdefault(key, TemporalSmoother(self._smooth_win))
            label = smoother.update(raw_label)
            cbuf = self._hand_confs.setdefault(key, deque(maxlen=self._smooth_win))
            if raw_label == label:
                cbuf.append(raw_conf)
            conf = float(sum(cbuf) / len(cbuf)) if cbuf else raw_conf

            prev = per_person_best.get(pid)
            is_em = label in em_labels
            if prev is None or (is_em and prev[0] not in em_labels) or (is_em == (prev[0] in em_labels) and conf > prev[1]):
                per_person_best[pid] = (label, conf, hand)

        alerts: list[PcvsAlert] = []
        for pid, (label, conf, hand) in per_person_best.items():
            triggered, held = self.em_monitor.update(pid, label, conf, timestamp)
            if triggered:
                last_t = self._last_wave_alert.get(pid, -1e9)
                if (timestamp - last_t) >= cooldown:
                    self._last_wave_alert[pid] = timestamp
                    alerts.append(
                        PcvsAlert(
                            confidence=conf,
                            severity="high",
                            inactive_seconds=held,
                            reason="emergency_gesture",
                            features={
                                "kind": "wave",
                                "gesture": label,
                                "hand": getattr(hand, "handedness", "Unknown"),
                                "held_seconds": round(held, 2),
                                "person_id": pid,
                            },
                        )
                    )
        return alerts


# ───────────────────────── PCVS HTTP API & MJPEG Reader ─────────────────────────


class PcvsApi:
    def __init__(self, base: str, key: str) -> None:
        import requests

        self.base = base.rstrip("/")
        self.s = requests.Session()
        self.s.headers["X-AI-Key"] = key

    def cameras(self) -> list[dict[str, Any]]:
        r = self.s.get(self.base + "/api/ai/cameras", timeout=10)
        if r.status_code == 401:
            raise SystemExit("Server từ chối khóa AI (401). Kiểm tra --key / --key-file.")
        r.raise_for_status()
        return r.json()["data"]

    def post_alert(self, code: str, alert: PcvsAlert) -> bool:
        r = self.s.post(self.base + "/api/ai/fall", json=alert.to_payload(code), timeout=10)
        if r.status_code == 200:
            return True
        log.info("Server không nhận cảnh báo %s: %s %s", code, r.status_code, r.text[:160])
        return False

    def heartbeat(self, payload: dict[str, Any]) -> None:
        self.s.post(self.base + "/api/ai/heartbeat", json=payload, timeout=5)

    def stream(self, code: str):
        return self.s.get(f"{self.base}/api/cameras/{code}/stream", stream=True, timeout=(5, 20))


class MjpegReader(threading.Thread):
    """Đọc luồng MJPEG multipart từ `pcvs-demo/server.py`, chỉ giữ khung mới nhất."""

    def __init__(self, api: PcvsApi, code: str) -> None:
        super().__init__(daemon=True, name=f"read-{code}")
        self.api, self.code = api, code
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.seq = 0
        self.jpg: bytes | None = None
        self.t = 0.0
        self.ok = False
        self._crc: int | None = None

    def latest(self) -> tuple[int, bytes | None, float]:
        with self.lock:
            return self.seq, self.jpg, self.t

    def run(self) -> None:
        backoff = 1.0
        while not self.stop_ev.is_set():
            try:
                with self.api.stream(self.code) as r:
                    if r.status_code != 200:
                        raise RuntimeError(f"HTTP {r.status_code}")
                    backoff = 1.0
                    buf = b""
                    for chunk in r.iter_content(65536):
                        if self.stop_ev.is_set():
                            return
                        buf += chunk
                        while True:
                            i = buf.find(b"Content-Length:")
                            if i < 0:
                                buf = buf[-64:]
                                break
                            j = buf.find(b"\r\n\r\n", i)
                            if j < 0:
                                break
                            n = int(buf[i + 15 : buf.find(b"\r\n", i)].strip())
                            if len(buf) < j + 4 + n:
                                break
                            self._push(buf[j + 4 : j + 4 + n])
                            buf = buf[j + 4 + n :]
            except Exception as exc:
                if self.ok:
                    log.warning("Mất luồng %s: %s", self.code, exc)
                self.ok = False
            self.stop_ev.wait(min(backoff, 15.0))
            backoff *= 2

    def _push(self, jpg: bytes) -> None:
        crc = zlib.crc32(jpg)
        if crc == self._crc:
            return
        self._crc = crc
        with self.lock:
            self.jpg, self.t = jpg, time.time()
            self.seq += 1
        if not self.ok:
            log.info("Đang nhận hình %s", self.code)
        self.ok = True


def main() -> int:
    import cv2
    import requests

    ap = argparse.ArgumentParser(description="PCVS AI Worker (Ensemble RF+ST-GCN + Google Gesture)")
    ap.add_argument("--server", default=os.environ.get("PCVS_SERVER", "http://127.0.0.1:8882"))
    ap.add_argument("--key", default=os.environ.get("PCVS_AI_KEY", ""))
    ap.add_argument("--key-file", default="/opt/pcvs-demo/data/ai.key")
    ap.add_argument("--fall-config", default="configs/fall_config.yaml")
    ap.add_argument("--gesture-config", default="configs/gesture_config.yaml")
    ap.add_argument("--model", default=None, help="Đường dẫn YOLO pose (mặc định đọc từ fall_config.yaml).")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda:0")
    ap.add_argument("--node", default=os.environ.get("PCVS_NODE", "may-ai-1"))
    ap.add_argument("--poll", type=float, default=10.0)
    ap.add_argument("--selftest", metavar="IMAGE", help="Chạy thử trên 1 ảnh rồi thoát.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    fall_cfg = load_config(args.fall_config)
    gesture_cfg = load_config(args.gesture_config)
    models = SharedModels(fall_cfg, gesture_cfg, yolo_path=args.model, device=args.device)

    if args.selftest:
        img = cv2.imread(args.selftest)
        if img is None:
            raise SystemExit(f"Không đọc được ảnh: {args.selftest}")
        engine = PcvsCameraEngine(0, models)
        t0 = time.time()
        n_persons, alerts = engine.process_frame(img, time.time())
        log.info("Selftest: %d người, %d cảnh báo trong %.0f ms", n_persons, len(alerts), (time.time() - t0) * 1000)
        return 0

    key = args.key or (Path(args.key_file).read_text(encoding="utf-8").strip() if Path(args.key_file).exists() else "")
    if not key:
        raise SystemExit("Thiếu khóa AI: dùng --key, PCVS_AI_KEY hoặc --key-file.")
    api = PcvsApi(args.server, key)
    log.info("PCVS AI worker (Ensemble+GoogleGesture) '%s' -> %s (device=%s)", args.node, args.server, models.device)

    cams: dict[str, dict[str, Any]] = {}
    cam_counter = 0
    last_poll = last_beat = 0.0

    try:
        while True:
            now = time.time()
            if now - last_poll >= args.poll:
                last_poll = now
                try:
                    infos = {c["code"]: c for c in api.cameras()}
                except requests.RequestException as exc:
                    log.warning("Không lấy được danh sách camera: %s", exc)
                    infos = None
                if infos is not None:
                    for code in list(cams):
                        if code not in infos:
                            cams.pop(code)["reader"].stop_ev.set()
                            log.info("Bỏ camera %s", code)
                    for code, info in infos.items():
                        if code in cams:
                            cams[code]["engine"].set_settings(info.get("settings"))
                        else:
                            cam_counter += 1
                            rd = MjpegReader(api, code)
                            rd.start()
                            cams[code] = {
                                "code": code,
                                "reader": rd,
                                "engine": PcvsCameraEngine(cam_counter, models, info.get("settings")),
                                "last_seq": 0,
                                "frames": 0,
                                "persons": 0,
                                "t_started": time.time(),
                                "infer_ms": [],
                            }
                            log.info("Thêm camera %s", code)

            worked = False
            for c in list(cams.values()):
                seq, jpg, ts = c["reader"].latest()
                if jpg is None or seq == c["last_seq"]:
                    continue
                c["last_seq"] = seq
                if time.time() - ts > 5.0:
                    continue
                frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                worked = True
                t0 = time.time()
                n_persons, alerts = c["engine"].process_frame(frame, ts)
                c["infer_ms"] = (c["infer_ms"] + [(time.time() - t0) * 1000.0])[-30:]
                c["frames"] += 1
                c["persons"] = n_persons
                for alert in alerts:
                    kind = alert.features.get("kind", "fall")
                    log.warning("CẢNH BÁO [%s] %s: conf=%.0f%% %s", kind.upper(), c["code"], alert.confidence * 100, alert.features)
                    try:
                        api.post_alert(c["code"], alert)
                    except requests.RequestException as exc:
                        log.error("Không gửi được cảnh báo %s: %s", c["code"], exc)

            if time.time() - last_beat >= 5.0:
                last_beat = time.time()
                payload = {
                    "node": args.node,
                    "model": "ensemble_rf_stgcn+wave3" if models.emergency_mode == "wave" else "ensemble_rf_stgcn+google_gesture",
                    "device": models.device,
                    "cameras": [
                        {
                            "code": c["code"],
                            "streamOk": c["reader"].ok,
                            "persons": c["persons"],
                            "fps": round(c["frames"] / max(1.0, time.time() - c["t_started"]), 2),
                            "inferMs": round(float(np.mean(c["infer_ms"])), 1) if c["infer_ms"] else None,
                        }
                        for c in cams.values()
                    ],
                }
                try:
                    api.heartbeat(payload)
                except requests.RequestException:
                    pass
                for c in cams.values():
                    if time.time() - c["t_started"] > 30.0:
                        c["t_started"], c["frames"] = time.time(), 0

            if not worked:
                time.sleep(0.03)
    except KeyboardInterrupt:
        log.info("Dừng PCVS AI worker.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
