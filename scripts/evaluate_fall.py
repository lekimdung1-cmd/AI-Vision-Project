"""Đánh giá end-to-end Fall Detection (Ensemble RF + ST-GCN + State Machine) trên tập video mới."""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.video_source import VideoSource
from src.common.config import load_config, resolve_path
from src.fall_detection.fall_classifier import EnsembleFallClassifier, FallClassifier, STGCNFallClassifier
from src.fall_detection.feature_extractor import FallFeatureExtractor, FallFeatures
from src.fall_detection.geometric_scorer import GeometricScorer
from src.fall_detection.pose_estimator import PoseEstimator
from src.fall_detection.state_machine import FallState, FallStateMachine


def _build_classifier(fall_cfg: dict, min_conf: float):
    clf_cfg = fall_cfg.get("classifier", {})
    clf_type = str(clf_cfg.get("type", "rule_based"))
    seq_len = int(fall_cfg.get("buffer", {}).get("sequence_length", 15))
    rf_path = resolve_path(str(clf_cfg.get("model_path", "models/fall_detection/fall_rf.pkl")))
    stgcn_path = resolve_path(str(clf_cfg.get("stgcn_path", "models/fall_detection/fall_stgcn.pth")))

    if clf_type == "ensemble" and rf_path.exists() and stgcn_path.exists():
        return EnsembleFallClassifier(rf_path, stgcn_path, seq_len=seq_len, min_confidence=min_conf)
    if clf_type == "stgcn" and stgcn_path.exists():
        return STGCNFallClassifier(stgcn_path, seq_len=seq_len, min_confidence=min_conf)
    if clf_type in ("random_forest", "ensemble") and rf_path.exists():
        return FallClassifier(rf_path, seq_len=seq_len)
    return None


def _reset_classifier_buffers(clf) -> None:
    if clf is None:
        return
    for attr in ("_buffers", "_kp_buffers", "_box_buffers"):
        if hasattr(clf, attr):
            getattr(clf, attr).clear()
    if hasattr(clf, "rf"):
        _reset_classifier_buffers(clf.rf)
    if hasattr(clf, "stgcn"):
        _reset_classifier_buffers(clf.stgcn)


def evaluate_video(
    video_path: Path,
    pose: PoseEstimator,
    extractor: FallFeatureExtractor,
    scorer: GeometricScorer,
    classifier,
    fall_cfg: dict,
) -> bool:
    """Chạy Fall Detection trên 1 video và trả về True nếu phát hiện FALL_CONFIRMED."""
    sm = FallStateMachine(fall_cfg)
    _reset_classifier_buffers(classifier)
    pose.reset_tracker()
    history: dict[int, tuple[FallFeatures | None, object, float | None, float, deque[FallFeatures]]] = {}

    vs = VideoSource(str(video_path))
    vs.open()
    for pkt in vs.frames():
        h, w = pkt.frame.shape[:2]
        for person in pose.track(pkt.frame):
            prev_f, prev_kp, prev_y, prev_t, recent = history.get(
                person.track_id, (None, None, None, pkt.timestamp_sec, deque(maxlen=15))
            )
            dt = max(pkt.timestamp_sec - prev_t, 1.0 / max(vs.fps, 1.0))
            feats, hip_y = extractor.extract(
                keypoints=person.keypoints,
                bbox=person.bbox,
                frame_shape=(h, w),
                prev_features=prev_f,
                prev_keypoints=prev_kp,
                prev_hip_y_norm=prev_y,
                dt=dt,
            )
            recent.append(feats)
            history[person.track_id] = (feats, person.keypoints, hip_y, pkt.timestamp_sec, recent)

            has_fall_motion = any(
                f.valid
                and (
                    f.vertical_velocity >= 0.15
                    or f.angular_velocity >= 25.0
                    or f.motion_magnitude >= 0.012
                )
                for f in recent
            )

            geo_score = scorer.score(feats)
            ml_prob = None
            if classifier is not None:
                if hasattr(classifier, "rf"):
                    ml_prob = classifier.update_and_predict(person.track_id, feats, person.keypoints, person.bbox)
                elif hasattr(classifier, "_kp_buffers"):
                    ml_prob = classifier.update_and_predict(person.track_id, person.keypoints, person.bbox)
                else:
                    ml_prob = classifier.update_and_predict(person.track_id, feats)

            if ml_prob is not None:
                fusion_cfg = fall_cfg.get("fusion", {})
                if str(fusion_cfg.get("mode", "ml_priority")) == "max":
                    score = float(max(geo_score, ml_prob))
                else:
                    w_geo = float(fusion_cfg.get("geometric_weight", 0.0))
                    w_ml = float(fusion_cfg.get("ml_weight", 1.0))
                    score = float(np.clip(w_geo * geo_score + w_ml * ml_prob, 0.0, 1.0))
            elif classifier is not None:
                score = float(min(geo_score, 0.55))
            else:
                score = geo_score
            state = sm.update(person.track_id, score, pkt.timestamp_sec, has_fall_motion=has_fall_motion)
            if state == FallState.FALL_CONFIRMED:
                vs.close()
                return True
    return False


def collect_videos(dataset_dir: Path, subject: str | None) -> list[tuple[Path, int]]:
    """Thu thập đệ quy các video .mp4/.avi; nhãn 1 nếu thư mục cha bắt đầu bằng 'fall'."""
    videos = sorted(list(dataset_dir.rglob("*.mp4")) + list(dataset_dir.rglob("*.avi")))
    samples: list[tuple[Path, int]] = []
    for vid in videos:
        if subject and subject not in vid.parts:
            continue
        parent_name = vid.parent.name.lower()
        label = 1 if parent_name.startswith("fall") else 0
        samples.append((vid, label))
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Đánh giá Fall Detection end-to-end trên tập video.")
    parser.add_argument("--dataset", required=True, help="Thư mục dataset (GMDCSA-24, CAUCAFall...).")
    parser.add_argument("--subject", default=None, help="Lọc theo tên subject nếu muốn.")
    parser.add_argument("--config", default="configs/fall_config.yaml")
    parser.add_argument("--report", default="reports/fall_detection/cross_dataset_evaluation.json")
    args = parser.parse_args()

    fall_cfg = load_config(args.config)
    pose_cfg = fall_cfg.get("pose", {})
    track_cfg = fall_cfg.get("tracking", {})
    kp_cfg = fall_cfg.get("keypoints", {})
    min_conf = float(kp_cfg.get("min_confidence", 0.3))

    pose = PoseEstimator(
        model_path=str(pose_cfg.get("model", "yolo11n-pose.pt")),
        confidence=float(pose_cfg.get("confidence", 0.35)),
        iou=float(pose_cfg.get("iou", 0.45)),
        tracker=str(track_cfg.get("tracker", "botsort.yaml")),
        device="auto",
    )
    extractor = FallFeatureExtractor(min_keypoint_confidence=min_conf)
    scorer = GeometricScorer(fall_cfg)
    classifier = _build_classifier(fall_cfg, min_conf)

    samples = collect_videos(Path(args.dataset), args.subject)
    if not samples:
        print(f"[ERROR] Không tìm thấy video .mp4/.avi trong {args.dataset}")
        return 1

    tp = fp = tn = fn = 0
    details: list[dict[str, object]] = []
    for idx, (vid_path, y_true) in enumerate(samples, start=1):
        y_pred = int(evaluate_video(vid_path, pose, extractor, scorer, classifier, fall_cfg))
        if y_true == 1 and y_pred == 1:
            tp += 1
        elif y_true == 0 and y_pred == 1:
            fp += 1
        elif y_true == 0 and y_pred == 0:
            tn += 1
        else:
            fn += 1
        details.append({"video": str(vid_path.relative_to(args.dataset)), "label": y_true, "pred": y_pred})
        print(f"[{idx}/{len(samples)}] {vid_path.parent.name}/{vid_path.name}: true={y_true} pred={y_pred}")

    total = len(samples)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    missed_fall_rate = fn / (tp + fn) if (tp + fn) else 0.0

    report = {
        "dataset": args.dataset,
        "classifier": fall_cfg.get("classifier", {}).get("type", "rule_based"),
        "total_videos": total,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "missed_fall_rate": round(missed_fall_rate, 4),
        "details": details,
    }

    report_path = resolve_path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
