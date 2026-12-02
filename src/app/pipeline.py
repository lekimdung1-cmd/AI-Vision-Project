"""Pipeline điều phối chính kết nối VideoSource, Fall Detection, Hand Gesture và AlertManager."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Callable
import numpy as np

from src.alerts.alert_manager import AlertManager
from src.alerts.telegram_notifier import TelegramNotifier
from src.camera.video_source import VideoSource
from src.common.config import load_config, resolve_path
from src.common.logger import get_logger
from src.fall_detection.feature_extractor import (
    FallFeatureExtractor,
    FallFeatures,
    has_recent_fall_motion,
)
from src.fall_detection.geometric_scorer import GeometricScorer
from src.fall_detection.state_machine import FallState, FallStateMachine


COCO_SKELETON: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)


def _draw_body_pose(frame: np.ndarray, keypoints: np.ndarray, min_conf: float = 0.3) -> None:
    """Vẽ 17 điểm khớp cơ thể (COCO) và đường nối xương lên frame."""
    import cv2

    for a, b in COCO_SKELETON:
        if keypoints[a, 2] >= min_conf and keypoints[b, 2] >= min_conf:
            pt_a = (int(keypoints[a, 0]), int(keypoints[a, 1]))
            pt_b = (int(keypoints[b, 0]), int(keypoints[b, 1]))
            cv2.line(frame, pt_a, pt_b, (255, 255, 0), 2)

    for idx in range(len(keypoints)):
        if keypoints[idx, 2] >= min_conf:
            cx, cy = int(keypoints[idx, 0]), int(keypoints[idx, 1])
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)


def _draw_hand_landmarks(frame: np.ndarray, landmarks: np.ndarray) -> None:
    """Vẽ 21 điểm khớp bàn tay (MediaPipe) và đường nối ngón tay lên frame."""
    import cv2

    h, w = frame.shape[:2]
    pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 200, 255), 2)
    for px, py in pts:
        cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)


@dataclass
class _TrackHistory:
    """Lưu lịch sử frame trước của từng `track_id` để tính vận tốc."""

    prev_features: FallFeatures | None = None
    prev_keypoints: np.ndarray | None = None
    prev_hip_y_norm: float | None = None
    prev_timestamp: float = 0.0
    recent_features: deque[tuple[float, FallFeatures]] = field(default_factory=lambda: deque(maxlen=90))


class VisionPipeline:
    """Điều phối chạy Fall Detection và/hoặc Hand Gesture trên video hoặc webcam."""

    def __init__(
        self,
        mode: str = "both",
        system_config_path: str | Path = "configs/system_config.yaml",
        fall_config_path: str | Path = "configs/fall_config.yaml",
        gesture_config_path: str | Path = "configs/gesture_config.yaml",
    ) -> None:
        if mode not in ("fall", "gesture", "both"):
            raise ValueError(f"Mode không hợp lệ: {mode}. Chọn 'fall', 'gesture', hoặc 'both'.")

        self.mode = mode
        self.sys_cfg: dict[str, Any] = load_config(system_config_path)
        self.fall_cfg: dict[str, Any] = load_config(fall_config_path)
        self.gesture_cfg: dict[str, Any] = load_config(gesture_config_path)

        log_cfg = self.sys_cfg.get("logging", {})
        self.logger = get_logger(
            "ai_vision.pipeline",
            level=str(log_cfg.get("level", "INFO")),
            log_to_file=bool(log_cfg.get("log_to_file", False)),
            log_dir=str(log_cfg.get("log_dir", "logs")),
        )

        alerts_cfg = self.sys_cfg.get("alerts", {})
        notifier = TelegramNotifier()
        self.alert_manager = AlertManager(
            output_dir=str(alerts_cfg.get("output_dir", "outputs/events")),
            camera_id=str(alerts_cfg.get("camera_id", "CAM_001")),
            cooldown_seconds=float(alerts_cfg.get("cooldown_seconds", 30.0)),
            notifier=notifier if notifier.is_configured else None,
            auto_export=True,
        )
        self._save_evidence = bool(alerts_cfg.get("save_evidence", True))
        self._evidence_dir = resolve_path(str(alerts_cfg.get("evidence_dir", "outputs/events/evidence")))

        self._pose_estimator = None
        self._fall_extractor = None
        self._geo_scorer = None
        self._fall_classifier = None
        self._state_machine = None
        self._track_history: dict[int, _TrackHistory] = {}

        self._hand_landmarker = None
        self._gesture_extractor = None
        self._gesture_classifier = None
        self._emergency_monitor = None
        self._wave_detector = None
        self._emergency_mode = "wave"
        self._roi_cfg: dict[str, Any] | None = None
        self._smoothing_window = 5
        self._hand_smoothers: dict[int, Any] = {}
        self._hand_conf_hist: dict[int, deque[float]] = {}
        self._hand_last_seen: dict[int, float] = {}
        self._hand_grace_seconds = 0.5

        if mode in ("fall", "both"):
            self._init_fall_module()
        if mode in ("gesture", "both"):
            self._init_gesture_module()

    def _init_fall_module(self) -> None:
        kp_cfg = self.fall_cfg.get("keypoints", {})
        device_mode = str(self.sys_cfg.get("device", {}).get("mode", "auto"))

        self._ensure_pose_estimator()
        self._fall_extractor = FallFeatureExtractor(
            min_keypoint_confidence=float(kp_cfg.get("min_confidence", 0.3))
        )
        self._geo_scorer = GeometricScorer(self.fall_cfg)
        self._state_machine = FallStateMachine(self.fall_cfg)

        clf_cfg = self.fall_cfg.get("classifier", {})
        clf_type = str(clf_cfg.get("type", "rule_based"))
        seq_len = int(self.fall_cfg.get("buffer", {}).get("sequence_length", 15))
        rf_path = resolve_path(str(clf_cfg.get("model_path", "models/fall_detection/fall_rf.pkl")))
        stgcn_path = resolve_path(str(clf_cfg.get("stgcn_path", "models/fall_detection/fall_stgcn.pth")))

        if clf_type == "ensemble" and rf_path.exists() and stgcn_path.exists():
            from src.fall_detection.fall_classifier import EnsembleFallClassifier

            self._fall_classifier = EnsembleFallClassifier(
                rf_path,
                stgcn_path,
                seq_len=seq_len,
                min_confidence=float(kp_cfg.get("min_confidence", 0.3)),
                device=device_mode,
            )
            self.logger.info("Đã nạp Ensemble (RF + ST-GCN) FallClassifier.")
        elif clf_type == "stgcn" and stgcn_path.exists():
            from src.fall_detection.fall_classifier import STGCNFallClassifier

            self._fall_classifier = STGCNFallClassifier(
                stgcn_path,
                seq_len=seq_len,
                min_confidence=float(kp_cfg.get("min_confidence", 0.3)),
                device=device_mode,
            )
            self.logger.info("Đã nạp ST-GCN FallClassifier: %s", stgcn_path)
        elif clf_type in ("random_forest", "ensemble") and rf_path.exists():
            from src.fall_detection.fall_classifier import FallClassifier

            self._fall_classifier = FallClassifier(rf_path, seq_len=seq_len)
            self.logger.info("Đã nạp Random Forest FallClassifier: %s", rf_path)
        elif clf_type != "rule_based":
            self.logger.warning("Không tìm thấy model checkpoint (%s), dùng GeometricScorer baseline.", clf_type)

    def _init_gesture_module(self) -> None:
        from src.hand_gesture.gesture_classifier import EmergencyGestureMonitor
        from src.hand_gesture.hand_landmarker import GestureRecognizerWrapper, HandLandmarkerWrapper
        from src.hand_gesture.wave_detector import WaveHelpDetector

        mp_cfg = self.gesture_cfg.get("mediapipe", {})
        clf_cfg = self.gesture_cfg.get("classifier", {})
        pred_cfg = self.gesture_cfg.get("prediction", {})
        smooth_cfg = self.gesture_cfg.get("smoothing", {})
        em_cfg = self.gesture_cfg.get("emergency", {})
        unknown_label = str(self.gesture_cfg.get("gestures", {}).get("unknown_label", "UNKNOWN"))
        conf_th = float(pred_cfg.get("confidence_threshold", 0.45))

        self._emergency_mode = str(em_cfg.get("mode", "wave")).lower()
        self._hand_grace_seconds = float(em_cfg.get("max_gap_seconds", 0.5))
        self._smoothing_window = int(smooth_cfg.get("window_size", 3))

        if self._emergency_mode == "wave":
            kp_min = float(self.fall_cfg.get("keypoints", {}).get("min_confidence", 0.3))
            self._wave_detector = WaveHelpDetector(
                window_seconds=float(em_cfg.get("wave_window_seconds", 3.0)),
                min_swings=int(em_cfg.get("wave_min_swings", 3)),
                min_swing_ratio=float(em_cfg.get("wave_min_swing_ratio", 0.20)),
                min_amplitude=float(em_cfg.get("wave_min_amplitude", 0.35)),
                min_keypoint_confidence=kp_min,
            )
            self._ensure_pose_estimator()
            self.logger.info(
                "Đã bật chế độ vẫy tay cầu cứu (qua lại / lên xuống >= %d nhịp).",
                self._wave_detector.min_swings,
            )
            return

        clf_type = str(clf_cfg.get("type", "mediapipe"))
        if clf_type == "mediapipe":
            self._hand_landmarker = GestureRecognizerWrapper(
                model_path=str(
                    mp_cfg.get("recognizer_model_path", "models/hand_gesture/gesture_recognizer.task")
                ),
                num_hands=int(mp_cfg.get("num_hands", 2)),
                min_detection_confidence=float(mp_cfg.get("min_hand_detection_confidence", 0.35)),
                min_presence_confidence=float(mp_cfg.get("min_hand_presence_confidence", 0.35)),
                min_tracking_confidence=float(mp_cfg.get("min_tracking_confidence", 0.35)),
                min_gesture_score=conf_th,
                unknown_label=unknown_label,
            )
            self._gesture_extractor = None
            self._gesture_classifier = None
            self.logger.info("Đã nạp Google MediaPipe GestureRecognizer (pre-trained).")
        else:
            from src.hand_gesture.feature_extractor import GestureFeatureExtractor
            from src.hand_gesture.gesture_classifier import GestureClassifier

            self._hand_landmarker = HandLandmarkerWrapper(
                model_path=str(mp_cfg.get("model_path", "models/hand_gesture/hand_landmarker.task")),
                num_hands=int(mp_cfg.get("num_hands", 2)),
                min_detection_confidence=float(mp_cfg.get("min_hand_detection_confidence", 0.35)),
                min_presence_confidence=float(mp_cfg.get("min_hand_presence_confidence", 0.35)),
                min_tracking_confidence=float(mp_cfg.get("min_tracking_confidence", 0.35)),
            )
            self._gesture_extractor = GestureFeatureExtractor()
            model_key = "mlp_model_path" if clf_type == "mlp" else "rf_model_path"
            self._gesture_classifier = GestureClassifier(
                model_path=str(clf_cfg.get(model_key, "models/hand_gesture/gesture_rf.pkl")),
                label_encoder_path=str(
                    clf_cfg.get("label_encoder_path", "models/hand_gesture/label_encoder.pkl")
                ),
                scaler_path=str(clf_cfg.get("scaler_path", "models/hand_gesture/feature_scaler.pkl"))
                if clf_type == "mlp"
                else None,
                confidence_threshold=conf_th,
                unknown_label=unknown_label,
                smoothing_window=int(smooth_cfg.get("window_size", 3)),
            )
        em_cfg = self.gesture_cfg.get("emergency", {})
        self._hand_grace_seconds = float(em_cfg.get("max_gap_seconds", 0.5))
        if bool(em_cfg.get("enabled", True)):
            self._emergency_monitor = EmergencyGestureMonitor(
                emergency_labels=em_cfg.get("labels", ["OPEN_PALM"]),
                hold_seconds=float(em_cfg.get("hold_seconds", 1.5)),
                min_confidence=float(em_cfg.get("min_confidence", 0.55)),
                max_gap_seconds=self._hand_grace_seconds,
            )

        roi_cfg = self.gesture_cfg.get("roi", {})
        self._roi_cfg = roi_cfg if bool(roi_cfg.get("enabled", True)) else None
        self._smoothing_window = int(smooth_cfg.get("window_size", 5))
        if self._roi_cfg is not None:
            self._ensure_pose_estimator()

    def _ensure_pose_estimator(self) -> None:
        """Dùng chung 1 YOLO Pose cho cả Fall Detection và định vị cổ tay của Hand Gesture."""
        if self._pose_estimator is not None:
            return
        from src.fall_detection.pose_estimator import PoseEstimator

        pose_cfg = self.fall_cfg.get("pose", {})
        track_cfg = self.fall_cfg.get("tracking", {})
        self._pose_estimator = PoseEstimator(
            model_path=str(pose_cfg.get("model", "yolo11n-pose.pt")),
            confidence=float(pose_cfg.get("confidence", 0.5)),
            iou=float(pose_cfg.get("iou", 0.45)),
            tracker=str(track_cfg.get("tracker", "botsort.yaml")),
            device=str(self.sys_cfg.get("device", {}).get("mode", "auto")),
        )

    def run(
        self,
        source: str | int,
        display: bool = True,
        save_video_path: str | Path | None = None,
        on_frame: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        stop_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Chạy pipeline trên video, webcam hoặc RTSP và xuất báo cáo sự kiện."""
        import cv2

        frame_cfg = self.sys_cfg.get("frame", {})
        cam_cfg = self.sys_cfg.get("camera", {})
        video = VideoSource(
            source=source,
            target_width=frame_cfg.get("resize_width"),
            target_height=frame_cfg.get("resize_height"),
            capture_width=cam_cfg.get("width"),
            capture_height=cam_cfg.get("height"),
            max_reconnects=int(cam_cfg.get("max_reconnects", 0)),
            reconnect_delay=float(cam_cfg.get("reconnect_delay", 3.0)),
            rtsp_transport=str(cam_cfg.get("rtsp_transport", "tcp")),
            rtsp_timeout_ms=int(cam_cfg.get("rtsp_timeout_ms", 5000)),
            drop_stale_frames=bool(cam_cfg.get("drop_stale_frames", True)),
        )
        video.open()

        writer = None
        out_video_path = resolve_path(save_video_path) if save_video_path is not None else None
        if out_video_path is not None:
            out_video_path.parent.mkdir(parents=True, exist_ok=True)

        processed_frames = 0
        fps_ema = 0.0
        prev_wall = time.monotonic()
        try:
            for pkt in video.frames():
                if stop_check is not None and stop_check():
                    break

                annotated = pkt.frame.copy()
                h, w = annotated.shape[:2]
                if out_video_path is not None and writer is None:
                    writer = cv2.VideoWriter(
                        str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), video.fps, (w, h)
                    )
                raw = pkt.raw_frame if pkt.raw_frame is not None else pkt.frame

                persons = (
                    self._pose_estimator.track(pkt.frame) if self._pose_estimator is not None else []
                )

                if self._fall_extractor is not None:
                    self._process_fall_frame(annotated, pkt.timestamp_sec, (h, w), persons)

                if self._hand_landmarker is not None or self._wave_detector is not None:
                    self._process_gesture_frame(annotated, pkt.timestamp_sec, raw, persons)

                now_wall = time.monotonic()
                dt_wall = max(now_wall - prev_wall, 1e-6)
                prev_wall = now_wall
                inst_fps = 1.0 / dt_wall
                fps_ema = inst_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * inst_fps)
                hud = f"FPS:{fps_ema:4.1f} | RAW:{raw.shape[1]}x{raw.shape[0]} | {self.mode.upper()}"
                cv2.putText(
                    annotated, hud, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 2
                )

                if writer is not None:
                    writer.write(annotated)

                if on_frame is not None:
                    on_frame(
                        annotated,
                        {
                            "frame_index": processed_frames + 1,
                            "fps": round(fps_ema, 1),
                            "raw_size": f"{raw.shape[1]}x{raw.shape[0]}",
                            "events_count": len(self.alert_manager.events),
                        },
                    )

                if display:
                    cv2.imshow("AI Vision System", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                processed_frames += 1
        except KeyboardInterrupt:
            self.logger.info("Đã dừng pipeline theo yêu cầu người dùng (Ctrl+C).")
        finally:
            if writer is not None:
                writer.release()
            if display:
                cv2.destroyAllWindows()
            self.alert_manager.flush()

        json_path = self.alert_manager.export_json()
        csv_path = self.alert_manager.export_csv()
        return {
            "processed_frames": processed_frames,
            "events_count": len(self.alert_manager.events),
            "events_json": str(json_path),
            "events_csv": str(csv_path),
        }

    def _process_fall_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        frame_shape: tuple[int, int],
        persons: list[Any],
    ) -> None:
        import cv2

        assert self._pose_estimator is not None
        assert self._fall_extractor is not None
        assert self._geo_scorer is not None
        assert self._state_machine is not None

        for person in persons:
            hist = self._track_history.setdefault(
                person.track_id, _TrackHistory(prev_timestamp=timestamp)
            )
            dt = max(timestamp - hist.prev_timestamp, 1.0 / 30.0)
            feats, hip_y = self._fall_extractor.extract(
                keypoints=person.keypoints,
                bbox=person.bbox,
                frame_shape=frame_shape,
                prev_features=hist.prev_features,
                prev_keypoints=hist.prev_keypoints,
                prev_hip_y_norm=hist.prev_hip_y_norm,
                dt=dt,
            )
            hist.prev_features = feats
            hist.prev_keypoints = person.keypoints
            hist.prev_hip_y_norm = hip_y
            hist.prev_timestamp = timestamp
            hist.recent_features.append((timestamp, feats))

            has_fall_motion = has_recent_fall_motion(hist.recent_features)

            geo_score = self._geo_scorer.score(feats)
            ml_prob = None
            if self._fall_classifier is not None:
                if hasattr(self._fall_classifier, "rf"):
                    ml_prob = self._fall_classifier.update_and_predict(
                        person.track_id, feats, person.keypoints, person.bbox
                    )
                elif hasattr(self._fall_classifier, "_kp_buffers"):
                    ml_prob = self._fall_classifier.update_and_predict(
                        person.track_id, person.keypoints, person.bbox
                    )
                else:
                    ml_prob = self._fall_classifier.update_and_predict(person.track_id, feats)
            if ml_prob is not None:
                fusion_cfg = self.fall_cfg.get("fusion", {})
                fusion_mode = str(fusion_cfg.get("mode", "ml_priority"))
                if fusion_mode == "max":
                    score = float(max(geo_score, ml_prob))
                else:
                    w_geo = float(fusion_cfg.get("geometric_weight", 0.0))
                    w_ml = float(fusion_cfg.get("ml_weight", 1.0))
                    score = float(np.clip(w_geo * geo_score + w_ml * ml_prob, 0.0, 1.0))
            elif self._fall_classifier is not None:
                # Trong 14 frame đầu chờ đủ cửa sổ 15-frame: không để geo tự kích hoạt FALL_CONFIRMED
                score = float(min(geo_score, 0.55))
            else:
                score = geo_score

            state = self._state_machine.update(
                person.track_id, score, timestamp, has_fall_motion=has_fall_motion
            )

            x1, y1, x2, y2 = [int(v) for v in person.bbox]
            color = (0, 0, 255) if state == FallState.FALL_CONFIRMED else (0, 255, 0)
            _draw_body_pose(
                frame,
                person.keypoints,
                min_conf=self._fall_extractor.min_keypoint_confidence,
            )
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"ID:{person.track_id} {state.value} ({score:.2f})",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

            if state == FallState.FALL_CONFIRMED and self.alert_manager.can_trigger(
                "FALL_CONFIRMED", person_id=person.track_id
            ):
                evidence_path = None
                if self._save_evidence:
                    self._evidence_dir.mkdir(parents=True, exist_ok=True)
                    img_file = self._evidence_dir / f"fall_id{person.track_id}_{int(timestamp * 1000)}.jpg"
                    cv2.imwrite(str(img_file), frame)
                    evidence_path = str(img_file)
                self.alert_manager.record_event(
                    event_type="FALL_CONFIRMED",
                    confidence=score,
                    person_id=person.track_id,
                    evidence_path=evidence_path,
                    metadata={
                        "geometric_score": geo_score,
                        "ml_probability": ml_prob,
                        "torso_angle": feats.torso_angle,
                        "aspect_ratio": feats.aspect_ratio,
                    },
                )

        self._state_machine.prune_stale_tracks(timestamp)
        stale_tids = [
            tid for tid, h in self._track_history.items() if (timestamp - h.prev_timestamp) > 15.0
        ]
        if stale_tids:
            for tid in stale_tids:
                del self._track_history[tid]
            if self._fall_classifier is not None and hasattr(self._fall_classifier, "prune_stale_tracks"):
                self._fall_classifier.prune_stale_tracks(set(self._track_history.keys()))

    def _process_gesture_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        raw_frame: np.ndarray | None = None,
        persons: list[Any] | None = None,
    ) -> None:
        import cv2
        from src.hand_gesture.gesture_classifier import TemporalSmoother
        from src.hand_gesture.roi import detect_hands_with_rois

        if self._wave_detector is not None:
            for row, person in enumerate(persons or []):
                if self._fall_extractor is None:
                    _draw_body_pose(frame, person.keypoints, min_conf=self._wave_detector.min_kp_conf)
                st = self._wave_detector.update(person.track_id, person.keypoints, person.bbox, timestamp)
                if st.swings > 0 or st.triggered:
                    label_txt = (
                        f"ID:{person.track_id} WAVE HELP! ({st.swings}/{st.required_swings})"
                        if st.triggered
                        else f"ID:{person.track_id} WAVE {st.swings}/{st.required_swings} ({st.hand})"
                    )
                    color = (0, 0, 255) if st.triggered else (255, 200, 0)
                    cv2.putText(
                        frame, label_txt, (10, 30 + row * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
                    )
                if st.triggered and self.alert_manager.can_trigger(
                    "EMERGENCY_GESTURE", person_id=person.track_id
                ):
                    evidence_path = None
                    if self._save_evidence:
                        self._evidence_dir.mkdir(parents=True, exist_ok=True)
                        img_file = self._evidence_dir / f"wave_id{person.track_id}_{int(timestamp * 1000)}.jpg"
                        cv2.imwrite(str(img_file), frame)
                        evidence_path = str(img_file)
                    self.alert_manager.record_event(
                        event_type="EMERGENCY_GESTURE",
                        confidence=st.confidence,
                        person_id=person.track_id,
                        evidence_path=evidence_path,
                        metadata={
                            "label": "WAVE_HELP",
                            "hand": st.hand,
                            "axis": st.axis,
                            "swings": st.swings,
                            "amplitude": st.amplitude,
                        },
                    )
            self._wave_detector.prune_stale_tracks(timestamp)
            return

        assert self._hand_landmarker is not None

        src_frame = raw_frame if raw_frame is not None else frame
        hands = detect_hands_with_rois(
            self._hand_landmarker,
            src_frame,
            frame.shape[:2],
            persons or [],
            self._roi_cfg,
            fallback_frame=frame,
        )

        seen_keys = {h.key for h in hands}
        seen_pids = {h.person_id for h in hands}
        for key in list(self._hand_smoothers):
            if key not in seen_keys and (timestamp - self._hand_last_seen.get(key, 0.0)) > self._hand_grace_seconds:
                del self._hand_smoothers[key]
                self._hand_conf_hist.pop(key, None)
                self._hand_last_seen.pop(key, None)

        if self._emergency_monitor is not None:
            for pid in list(self._emergency_monitor._hold_start):
                if pid not in seen_pids and (timestamp - self._hand_last_seen.get(pid, 0.0)) > self._hand_grace_seconds:
                    self._emergency_monitor.reset(pid)

        raw_h, raw_w = src_frame.shape[:2]
        iso_scale = float(max(raw_w, raw_h, 1))
        per_person_best: dict[int, tuple[str, float, Any]] = {}
        hand_preds: list[tuple[int, int, str, float, Any]] = []
        for assigned in hands:
            hand = assigned.detection
            key, idx = assigned.key, assigned.person_id
            self._hand_last_seen[key] = timestamp
            self._hand_last_seen[idx] = timestamp
            _draw_hand_landmarks(frame, hand.landmarks)

            if getattr(hand, "gesture_label", None) is not None:
                raw_label = str(hand.gesture_label)
                raw_conf = float(hand.gesture_score)
            else:
                assert self._gesture_extractor is not None
                assert self._gesture_classifier is not None
                # Đưa (x, y) về tỷ lệ pixel vuông 1:1 để tránh méo hình trên cam 16:9 / điện thoại dọc 9:16
                iso_lm = np.asarray(hand.landmarks, dtype=np.float32).copy()
                iso_lm[:, 0] *= raw_w / iso_scale
                iso_lm[:, 1] *= raw_h / iso_scale
                feats = self._gesture_extractor.extract(iso_lm)
                raw_pred = self._gesture_classifier.predict(feats, apply_smoothing=False)
                raw_label = raw_pred.label
                raw_conf = float(raw_pred.confidence)

            smoother = self._hand_smoothers.setdefault(key, TemporalSmoother(self._smoothing_window))
            label = smoother.update(raw_label)
            conf_buf = self._hand_conf_hist.setdefault(key, deque(maxlen=self._smoothing_window))
            if raw_label == label:
                conf_buf.append(raw_conf)
            confidence = float(sum(conf_buf) / len(conf_buf)) if conf_buf else raw_conf
            hand_preds.append((key, idx, label, confidence, hand))

            em_labels = self._emergency_monitor.emergency_labels if self._emergency_monitor else set()
            prev = per_person_best.get(idx)
            is_em = label in em_labels
            if prev is None or (is_em and prev[0] not in em_labels) or (is_em == (prev[0] in em_labels) and confidence > prev[1]):
                per_person_best[idx] = (label, confidence, hand)

        person_em_state: dict[int, tuple[bool, float]] = {}
        if self._emergency_monitor is not None:
            for idx, (label, confidence, _) in per_person_best.items():
                person_em_state[idx] = self._emergency_monitor.update(idx, label, confidence, timestamp)

        for row, (_, idx, label, confidence, _) in enumerate(hand_preds):
            triggered, held = person_em_state.get(idx, (False, 0.0))
            is_em_label = self._emergency_monitor is not None and label in self._emergency_monitor.emergency_labels
            text = f"ID:{idx} {label} ({confidence:.2f})"
            if is_em_label and held > 0.0:
                text += f" HOLD:{held:.1f}/{self._emergency_monitor.hold_seconds:.1f}s"
            text_color = (0, 0, 255) if (triggered and is_em_label) else (255, 200, 0)
            cv2.putText(
                frame,
                text,
                (10, 30 + row * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                text_color,
                2,
            )

        for idx, (label, confidence, hand) in per_person_best.items():
            triggered, held = person_em_state.get(idx, (False, 0.0))
            if triggered and self.alert_manager.can_trigger("EMERGENCY_GESTURE", person_id=idx):
                evidence_path = None
                if self._save_evidence:
                    self._evidence_dir.mkdir(parents=True, exist_ok=True)
                    img_file = self._evidence_dir / f"emergency_id{idx}_{int(timestamp * 1000)}.jpg"
                    cv2.imwrite(str(img_file), frame)
                    evidence_path = str(img_file)
                self.alert_manager.record_event(
                    event_type="EMERGENCY_GESTURE",
                    confidence=confidence,
                    person_id=idx,
                    evidence_path=evidence_path,
                    metadata={
                        "label": label,
                        "handedness": hand.handedness,
                        "held_seconds": round(held, 2),
                    },
                )
