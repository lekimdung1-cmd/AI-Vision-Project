"""Stream một tập con nhẹ từ HaGRID (CC BY-SA 4.0) để trích xuất 21 Hand Landmarks.

Ưu điểm cho máy ảo có ổ đĩa hạn chế:
- Dùng chế độ `streaming=True` của Hugging Face `datasets` -> KHÔNG tải hàng GB ảnh xuống ổ đĩa.
- Chỉ lưu kết quả 21 landmarks ra file CSV (< 2 MB) vào `datasets/hand_gesture/raw/`.
- Tự tải file `hand_landmarker.task` (~7.5 MB) của Google MediaPipe nếu chưa có.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
import urllib.request
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import resolve_path
from src.hand_gesture.hand_landmarker import HandLandmarkerWrapper


HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# Ánh xạ nhãn HaGRID sang 6 lớp MVP của dự án
HAGRID_TO_MVP: dict[str, str] = {
    "palm": "OPEN_PALM",
    "fist": "FIST",
    "like": "THUMBS_UP",
    "one": "POINTING",
    "ok": "OK_SIGN",
    # Các cử chỉ khác đưa vào lớp UNKNOWN để mô hình học cách từ chối
    "dislike": "UNKNOWN",
    "peace": "UNKNOWN",
    "stop": "UNKNOWN",
    "mute": "UNKNOWN",
    "call": "UNKNOWN",
}


def ensure_landmarker_model(model_path: Path) -> Path:
    """Tải `hand_landmarker.task` từ Google MediaPipe nếu chưa tồn tại."""
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Đang tải MediaPipe hand_landmarker.task về {model_path}...")
    urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(model_path))
    return model_path


def build_raw_headers() -> list[str]:
    headers = ["frame_id", "subject_id", "session_id", "gesture_label", "handedness"]
    for idx in range(21):
        headers.extend([f"lm_{idx}_x", f"lm_{idx}_y", f"lm_{idx}_z"])
    headers.extend(["hand_score", "timestamp"])
    return headers


def main() -> int:
    parser = argparse.ArgumentParser(description="Trích xuất 21 landmarks từ HaGRID subset (streaming).")
    parser.add_argument("--hf-dataset", default="ntsrigaud/hagrid-subset")
    parser.add_argument("--max-per-class", type=int, default=250, help="Số mẫu tối đa mỗi lớp MVP.")
    parser.add_argument("--model", default="models/hand_gesture/hand_landmarker.task")
    parser.add_argument("--output", default="datasets/hand_gesture/raw")
    args = parser.parse_args()

    try:
        import cv2
        from datasets import load_dataset
    except ImportError as exc:
        print(f"[ERROR] Thiếu thư viện ({exc}). Chạy: pip install mediapipe datasets")
        return 1

    model_path = ensure_landmarker_model(resolve_path(args.model))
    detector = HandLandmarkerWrapper(model_path=model_path, num_hands=1, min_detection_confidence=0.5)

    out_root = resolve_path(args.output)
    ds = load_dataset(args.hf_dataset, split="train", streaming=True)
    label_feature = ds.features.get("label")

    counts: Counter[str] = Counter()
    target_classes = {"OPEN_PALM", "FIST", "THUMBS_UP", "POINTING", "OK_SIGN", "UNKNOWN"}
    rows_by_subject: dict[str, list[list[object]]] = {}

    for idx, sample in enumerate(ds):
        if all(counts[c] >= args.max_per_class for c in target_classes):
            break

        raw_label = sample.get("label")
        if label_feature is not None and hasattr(label_feature, "int2str") and isinstance(raw_label, int):
            label_str = str(label_feature.int2str(raw_label)).lower()
        else:
            label_str = str(raw_label).lower()

        mvp_label = HAGRID_TO_MVP.get(label_str)
        if mvp_label is None or counts[mvp_label] >= args.max_per_class:
            continue

        pil_img = sample.get("image")
        if pil_img is None:
            continue
        rgb = np.asarray(pil_img.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        hands = detector.detect(bgr)
        if not hands:
            continue
        hand = hands[0]

        # Chia thành 5 nhóm subject giả lập (s0..s4) để prepare_dataset.py chia train/val/test độc lập
        subj_id = f"hagrid_s{counts[mvp_label] % 5}"
        row: list[object] = [idx, subj_id, "hagrid_001", mvp_label, hand.handedness]
        for x, y, z in hand.landmarks:
            row.extend([float(x), float(y), float(z)])
        row.extend([float(hand.score), datetime.now(timezone.utc).isoformat()])

        rows_by_subject.setdefault(subj_id, []).append(row)
        counts[mvp_label] += 1
        if sum(counts.values()) % 100 == 0:
            print(f"Đã trích xuất: {dict(counts)}")

    headers = build_raw_headers()
    for subj_id, rows in rows_by_subject.items():
        subj_dir = out_root / subj_id / "hagrid_001"
        subj_dir.mkdir(parents=True, exist_ok=True)
        csv_path = subj_dir / "hagrid_landmarks.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            writer.writerows(rows)

    print(f"Hoàn tất! Tổng mẫu thu được: {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
