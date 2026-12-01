"""Trích xuất chuỗi keypoints & kinematic features từ dataset Fall Detection (GMDCSA-24).

Tạo các cửa sổ chuỗi thời gian `(N, seq_len, 8)` và chia tập Train / Val / Test
theo từng Subject (không rò rỉ dữ liệu giữa các tập):
  - Train: Subject 1, Subject 2
  - Val:   Subject 4
  - Test:  Subject 3 (giữ độc lập để so sánh trực tiếp với Baseline 79.07%)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.video_source import VideoSource
from src.common.config import load_config, resolve_path
from src.fall_detection.feature_extractor import FallFeatureExtractor, FallFeatures
from src.fall_detection.geometric_scorer import GeometricScorer
from src.fall_detection.pose_estimator import PoseEstimator
from src.fall_detection.stgcn import normalize_skeleton_sequence


def features_to_vector(feats: FallFeatures) -> np.ndarray:
    """Chuyển `FallFeatures` thành vector 8 chiều đã chuẩn hóa khoảng giá trị."""
    return np.array(
        [
            np.clip(feats.torso_angle / 90.0, 0.0, 1.0),
            np.clip(feats.aspect_ratio / 3.0, 0.0, 1.0),
            np.clip(feats.hip_height_norm, 0.0, 1.0),
            np.clip(feats.vertical_velocity / 3.0, -1.0, 1.0),
            np.clip(feats.angular_velocity / 360.0, 0.0, 1.0),
            np.clip(feats.motion_magnitude * 20.0, 0.0, 1.0),
            np.clip(feats.mean_confidence, 0.0, 1.0),
            1.0 if feats.valid else 0.0,
        ],
        dtype=np.float32,
    )


def extract_video_sequences(
    video_path: Path,
    video_label: int,
    pose: PoseEstimator,
    extractor: FallFeatureExtractor,
    scorer: GeometricScorer,
    seq_len: int = 15,
    stride: int = 3,
) -> tuple[list[np.ndarray], list[np.ndarray], list[int], list[str]]:
    """Trích xuất đồng thời chuỗi `(seq_len, 8)` (RF/LSTM) và `(seq_len, 17, 5)` (ST-GCN)."""
    vs = VideoSource(str(video_path))
    vs.open()

    frame_vecs: list[np.ndarray] = []
    frame_kps: list[np.ndarray] = []
    frame_boxes: list[np.ndarray] = []
    frame_scores: list[float] = []
    prev_f: FallFeatures | None = None
    prev_kp: np.ndarray | None = None
    prev_y: float | None = None

    for pkt in vs.frames():
        h, w = pkt.frame.shape[:2]
        persons = pose.track(pkt.frame)
        if not persons:
            frame_vecs.append(np.zeros(8, dtype=np.float32))
            frame_kps.append(np.zeros((17, 3), dtype=np.float32))
            frame_boxes.append(np.array([0.0, 0.0, float(w), float(h)], dtype=np.float32))
            frame_scores.append(0.0)
            continue

        # Chọn người có confidence cao nhất trong frame
        person = max(persons, key=lambda p: p.confidence)
        feats, prev_y = extractor.extract(
            keypoints=person.keypoints,
            bbox=person.bbox,
            frame_shape=(h, w),
            prev_features=prev_f,
            prev_keypoints=prev_kp,
            prev_hip_y_norm=prev_y,
            dt=1.0 / max(vs.fps, 1.0),
        )
        prev_f, prev_kp = feats, person.keypoints
        frame_vecs.append(features_to_vector(feats))
        frame_kps.append(person.keypoints)
        frame_boxes.append(np.asarray(person.bbox, dtype=np.float32))
        frame_scores.append(scorer.score(feats))

    if len(frame_vecs) < seq_len:
        return [], [], [], []

    arr = np.stack(frame_vecs, axis=0)
    kps_arr = np.stack(frame_kps, axis=0)
    boxes_arr = np.stack(frame_boxes, axis=0)
    # Kết hợp geometric score + độ thấp của hông để bắt đúng đỉnh ngay cả với cú ngã thẳng camera (Fall forward)
    peak_signal = [s + 0.5 * (1.0 - float(v[2])) for s, v in zip(frame_scores, frame_vecs)]
    peak_idx = int(np.argmax(peak_signal)) if video_label == 1 else -1

    windows: list[np.ndarray] = []
    skel_windows: list[np.ndarray] = []
    labels: list[int] = []
    video_ids: list[str] = []
    vid_name = f"{video_path.parent.parent.name}/{video_path.parent.name}/{video_path.name}"

    for start in range(0, len(arr) - seq_len + 1, stride):
        end = start + seq_len
        windows.append(arr[start:end])
        skel_windows.append(
            normalize_skeleton_sequence(
                kps_arr[start:end],
                boxes_arr[start:end],
                min_confidence=extractor.min_keypoint_confidence,
            )
        )
        if video_label == 0:
            labels.append(0)
        else:
            # Gán nhãn 1 cho các cửa sổ chứa giai đoạn chuyển động ngã hoặc sau đỉnh ngã
            is_fall_window = end >= max(0, peak_idx - seq_len // 2)
            labels.append(1 if is_fall_window else 0)
        video_ids.append(vid_name)

    return windows, skel_windows, labels, video_ids


def build_dataset(
    dataset_dir: str | Path,
    output_dir: str | Path,
    config_path: str | Path,
    caucafall_dir: str | Path | None = None,
    seq_len: int = 15,
    stride: int = 3,
) -> dict[str, object]:
    """Xử lý GMDCSA-24 (và tùy chọn CAUCAFall, đều CC BY 4.0) -> `fall_sequences.npz`."""
    fall_cfg = load_config(config_path)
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

    split_map = {
        "train": ["Subject 1", "Subject 2"],
        "val": ["Subject 4"],
        "test": ["Subject 3"],
    }
    cauca_split_map = {
        "train": [f"Subject.{i}" for i in range(1, 8)],
        "val": ["Subject.8"],
        "test": ["Subject.9", "Subject.10"],
    }

    root = Path(dataset_dir)
    cauca_root = Path(caucafall_dir) if caucafall_dir else None
    cauca_subject_dirs = (
        {p.name: p for p in cauca_root.rglob("Subject.*") if p.is_dir()}
        if (cauca_root is not None and cauca_root.is_dir())
        else {}
    )
    out_path = resolve_path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    summary: dict[str, object] = {"seq_len": seq_len, "stride": stride, "splits": {}}

    for split_name, subjects in split_map.items():
        all_x: list[np.ndarray] = []
        all_s: list[np.ndarray] = []
        all_y: list[int] = []
        all_vids: list[str] = []

        for subj in subjects:
            s_dir = root / subj
            if not s_dir.is_dir():
                continue
            for label_name, label_val in (("Fall", 1), ("ADL", 0)):
                folder = s_dir / label_name
                if not folder.is_dir():
                    continue
                vids = sorted(folder.glob("*.mp4"))
                for idx, vid in enumerate(vids, start=1):
                    ws, sws, ls, vs = extract_video_sequences(
                        vid, label_val, pose, extractor, scorer, seq_len=seq_len, stride=stride
                    )
                    all_x.extend(ws)
                    all_s.extend(sws)
                    all_y.extend(ls)
                    all_vids.extend(vs)
                    print(f"[{split_name}] {subj}/{label_name}/{vid.name} ({idx}/{len(vids)}) -> {len(ws)} windows")

        if cauca_subject_dirs:
            for subj in cauca_split_map.get(split_name, []):
                s_dir = cauca_subject_dirs.get(subj)
                if s_dir is None or not s_dir.is_dir():
                    continue
                for action_dir in sorted(s_dir.iterdir()):
                    if not action_dir.is_dir():
                        continue
                    is_fall = action_dir.name.lower().startswith("fall")
                    label_val = 1 if is_fall else 0
                    label_tag = "Fall" if is_fall else "ADL"
                    vids = sorted(action_dir.glob("*.avi")) + sorted(action_dir.glob("*.mp4"))
                    for vid in vids:
                        ws, sws, ls, _ = extract_video_sequences(
                            vid, label_val, pose, extractor, scorer, seq_len=seq_len, stride=stride
                        )
                        all_x.extend(ws)
                        all_s.extend(sws)
                        all_y.extend(ls)
                        all_vids.extend([f"CAUCA/{subj}/{label_tag}/{vid.name}"] * len(ws))
                        print(f"[{split_name}] CAUCA/{subj}/{action_dir.name}/{vid.name} -> {len(ws)} windows")

        if all_x:
            arrays[f"X_{split_name}"] = np.stack(all_x, axis=0).astype(np.float32)
            arrays[f"S_{split_name}"] = np.stack(all_s, axis=0).astype(np.float32)
            arrays[f"y_{split_name}"] = np.asarray(all_y, dtype=np.int64)
            arrays[f"vid_{split_name}"] = np.asarray(all_vids)
        else:
            arrays[f"X_{split_name}"] = np.zeros((0, seq_len, 8), dtype=np.float32)
            arrays[f"S_{split_name}"] = np.zeros((0, seq_len, 17, 5), dtype=np.float32)
            arrays[f"y_{split_name}"] = np.zeros((0,), dtype=np.int64)
            arrays[f"vid_{split_name}"] = np.asarray([])

        pos_count = int(np.sum(arrays[f"y_{split_name}"] == 1))
        neg_count = int(np.sum(arrays[f"y_{split_name}"] == 0))
        summary["splits"][split_name] = {
            "subjects": subjects,
            "windows": int(len(all_y)),
            "fall_windows": pos_count,
            "normal_windows": neg_count,
        }

    npz_path = out_path / "fall_sequences.npz"
    np.savez_compressed(npz_path, **arrays)
    (out_path / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Đã lưu dataset tại: {npz_path}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Trích xuất chuỗi keypoints cho Fall Detection.")
    parser.add_argument("--dataset", required=True, help="Thư mục gốc GMDCSA-24.")
    parser.add_argument("--caucafall", default=None, help="Thư mục gốc CAUCAFall (tùy chọn, CC BY 4.0).")
    parser.add_argument("--output", default="datasets/fall_detection/processed")
    parser.add_argument("--config", default="configs/fall_config.yaml")
    parser.add_argument("--seq-len", type=int, default=15)
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()

    summary = build_dataset(
        args.dataset,
        args.output,
        args.config,
        caucafall_dir=args.caucafall,
        seq_len=args.seq_len,
        stride=args.stride,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
