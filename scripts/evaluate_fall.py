"""Đánh giá hiệu năng Fall Detection trên tập video GMDCSA-24 (Fall vs ADL).

Tính các chỉ số cấp sự kiện/video:
  - Accuracy, Precision, Recall, F1-score
  - Confusion Matrix (TP, FP, TN, FN)
  - Missed Fall Rate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.video_source import VideoSource
from src.common.config import load_config, resolve_path
from src.fall_detection.feature_extractor import FallFeatureExtractor, FallFeatures
from src.fall_detection.geometric_scorer import GeometricScorer
from src.fall_detection.pose_estimator import PoseEstimator
from src.fall_detection.state_machine import FallState, FallStateMachine


def evaluate_video(
    video_path: Path,
    pose: PoseEstimator,
    extractor: FallFeatureExtractor,
    scorer: GeometricScorer,
    fall_cfg: dict,
) -> bool:
    """Chạy Fall Detection trên 1 video và trả về True nếu phát hiện FALL_CONFIRMED."""
    sm = FallStateMachine(fall_cfg)
    history: dict[int, tuple[FallFeatures | None, object, float | None, float]] = {}

    vs = VideoSource(str(video_path))
    vs.open()
    for pkt in vs.frames():
        h, w = pkt.frame.shape[:2]
        for person in pose.track(pkt.frame):
            prev_f, prev_kp, prev_y, prev_t = history.get(
                person.track_id, (None, None, None, pkt.timestamp_sec)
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
            history[person.track_id] = (feats, person.keypoints, hip_y, pkt.timestamp_sec)
            score = scorer.score(feats)
            state = sm.update(person.track_id, score, pkt.timestamp_sec)
            if state == FallState.FALL_CONFIRMED:
                vs.close()
                return True
    return False


def collect_videos(dataset_dir: Path, subject: str | None) -> list[tuple[Path, int]]:
    """Thu thập danh sách `(video_path, label)` với label 1=Fall, 0=ADL."""
    samples: list[tuple[Path, int]] = []
    subject_dirs = [dataset_dir / subject] if subject else sorted(dataset_dir.glob("Subject*"))
    for s_dir in subject_dirs:
        if not s_dir.is_dir():
            continue
        for label_name, label_val in (("Fall", 1), ("ADL", 0)):
            folder = s_dir / label_name
            if folder.is_dir():
                for vid in sorted(folder.glob("*.mp4")):
                    samples.append((vid, label_val))
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Đánh giá Fall Detection trên tập video.")
    parser.add_argument("--dataset", required=True, help="Thư mục gốc GMDCSA-24.")
    parser.add_argument("--subject", default=None, help="Tên subject (vd: 'Subject 3').")
    parser.add_argument("--config", default="configs/fall_config.yaml")
    parser.add_argument("--report", default="reports/fall_detection/baseline_evaluation.json")
    args = parser.parse_args()

    fall_cfg = load_config(args.config)
    pose_cfg = fall_cfg.get("pose", {})
    track_cfg = fall_cfg.get("tracking", {})
    kp_cfg = fall_cfg.get("keypoints", {})

    pose = PoseEstimator(
        model_path=str(pose_cfg.get("model", "yolo11n-pose.pt")),
        confidence=float(pose_cfg.get("confidence", 0.35)),
        iou=float(pose_cfg.get("iou", 0.45)),
        tracker=str(track_cfg.get("tracker", "botsort.yaml")),
        device="auto",
    )
    extractor = FallFeatureExtractor(
        min_keypoint_confidence=float(kp_cfg.get("min_confidence", 0.3))
    )
    scorer = GeometricScorer(fall_cfg)

    samples = collect_videos(Path(args.dataset), args.subject)
    if not samples:
        print(f"[ERROR] Không tìm thấy video .mp4 trong {args.dataset}")
        return 1

    tp = fp = tn = fn = 0
    details: list[dict[str, object]] = []
    for idx, (vid_path, y_true) in enumerate(samples, start=1):
        y_pred = int(evaluate_video(vid_path, pose, extractor, scorer, fall_cfg))
        if y_true == 1 and y_pred == 1:
            tp += 1
        elif y_true == 0 and y_pred == 1:
            fp += 1
        elif y_true == 0 and y_pred == 0:
            tn += 1
        else:
            fn += 1
        details.append({"video": str(vid_path.name), "label": y_true, "pred": y_pred})
        print(f"[{idx}/{len(samples)}] {vid_path.parent.name}/{vid_path.name}: true={y_true} pred={y_pred}")

    total = len(samples)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    missed_fall_rate = fn / (tp + fn) if (tp + fn) else 0.0

    report = {
        "subject": args.subject or "ALL",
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
