"""So sánh tỷ lệ bắt bàn tay: dò toàn frame 640x480 (cũ) vs ROI cổ tay trên frame gốc (mới)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.video_source import VideoSource
from src.common.config import load_config
from src.fall_detection.pose_estimator import PoseEstimator
from src.hand_gesture.feature_extractor import GestureFeatureExtractor
from src.hand_gesture.gesture_classifier import GestureClassifier
from src.hand_gesture.hand_landmarker import GestureRecognizerWrapper, HandLandmarkerWrapper
from src.hand_gesture.roi import detect_hands_with_rois


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--label", default="OPEN_PALM", help="Cử chỉ đang giơ trong clip.")
    ap.add_argument("--segment", type=float, default=5.0, help="Gộp thống kê mỗi N giây.")
    args = ap.parse_args()

    sys_cfg = load_config("configs/system_config.yaml")
    fall_cfg = load_config("configs/fall_config.yaml")
    g_cfg = load_config("configs/gesture_config.yaml")
    mp_cfg, clf_cfg = g_cfg.get("mediapipe", {}), g_cfg.get("classifier", {})

    pose = PoseEstimator(
        fall_cfg["pose"]["model"], float(fall_cfg["pose"]["confidence"]),
        float(fall_cfg["pose"]["iou"]), fall_cfg["tracking"]["tracker"], "auto",
    )
    clf_type = str(clf_cfg.get("type", "mediapipe"))
    conf_th = float(g_cfg.get("prediction", {}).get("confidence_threshold", 0.55))
    if clf_type == "mediapipe":
        lm = GestureRecognizerWrapper(
            model_path=str(mp_cfg.get("recognizer_model_path", "models/hand_gesture/gesture_recognizer.task")),
            num_hands=int(mp_cfg.get("num_hands", 2)),
            min_detection_confidence=float(mp_cfg.get("min_hand_detection_confidence", 0.35)),
            min_presence_confidence=float(mp_cfg.get("min_hand_presence_confidence", 0.35)),
            min_gesture_score=conf_th,
        )
        clf = None
        ext = None
    else:
        lm = HandLandmarkerWrapper(
            model_path=str(mp_cfg.get("model_path", "models/hand_gesture/hand_landmarker.task")),
            num_hands=int(mp_cfg.get("num_hands", 2)),
            min_detection_confidence=float(mp_cfg.get("min_hand_detection_confidence", 0.35)),
            min_presence_confidence=float(mp_cfg.get("min_hand_presence_confidence", 0.35)),
        )
        is_mlp = clf_type == "mlp"
        clf = GestureClassifier(
            model_path=str(clf_cfg.get("mlp_model_path" if is_mlp else "rf_model_path")),
            label_encoder_path=str(clf_cfg.get("label_encoder_path")),
            scaler_path=str(clf_cfg.get("scaler_path")) if is_mlp else None,
            confidence_threshold=conf_th,
        )
        ext = GestureFeatureExtractor()
    roi_cfg = dict(g_cfg.get("roi", {}), enabled=True, fallback_full_frame=False)

    frame_cfg = sys_cfg.get("frame", {})
    vs = VideoSource(args.video, frame_cfg.get("resize_width"), frame_cfg.get("resize_height"))
    vs.open()
    seg: dict[int, list[int]] = {}

    def correct(dets: list) -> bool:
        if clf is None or ext is None:
            return any(getattr(d, "gesture_label", None) == args.label for d in dets)
        return any(
            clf.predict(ext.extract(d.landmarks), apply_smoothing=False).label == args.label for d in dets
        )

    for pkt in vs.frames():
        raw = pkt.raw_frame if pkt.raw_frame is not None else pkt.frame
        old = lm.detect(pkt.frame)
        persons = pose.track(pkt.frame)
        new = [h.detection for h in detect_hands_with_rois(lm, raw, pkt.frame.shape[:2], persons, roi_cfg)]
        s = seg.setdefault(int(pkt.timestamp_sec // args.segment), [0, 0, 0, 0, 0])
        s[0] += 1
        s[1] += bool(old)
        s[2] += correct(old)
        s[3] += bool(new)
        s[4] += correct(new)

    print(f"raw={raw.shape[1]}x{raw.shape[0]} label={args.label}")
    for k in sorted(seg):
        n, od, oc, nd, nc = seg[k]
        print(
            f"{k * args.segment:5.0f}-{(k + 1) * args.segment:3.0f}s | frames={n:4d} | "
            f"OLD hand={od / n:6.1%} {args.label}={oc / n:6.1%} | NEW hand={nd / n:6.1%} {args.label}={nc / n:6.1%}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
