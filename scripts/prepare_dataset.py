"""Tiền xử lý dữ liệu Hand Gesture: trích xuất 78 features và chia train/val/test theo subject.

Nguyên tắc chống Data Leakage:
- Chia tập dữ liệu dựa trên `subject_id` (người thực hiện), tuyệt đối không chia ngẫu nhiên
  từng frame để tránh model "học thuộc" bàn tay của người trong tập test.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import resolve_path
from src.hand_gesture.feature_extractor import GestureFeatureExtractor


def load_raw_gesture_csvs(
    raw_dir: Path, min_hand_score: float = 0.5
) -> list[dict[str, object]]:
    """Đọc toàn bộ file CSV raw và trích xuất 78 features cho mỗi dòng hợp lệ."""
    extractor = GestureFeatureExtractor()
    records: list[dict[str, object]] = []

    csv_files = sorted(raw_dir.rglob("*.csv"))
    for csv_file in csv_files:
        with csv_file.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                score = float(row.get("hand_score", 1.0))
                if score < min_hand_score:
                    continue

                landmarks = np.zeros((21, 3), dtype=np.float32)
                for idx in range(21):
                    landmarks[idx, 0] = float(row[f"lm_{idx}_x"])
                    landmarks[idx, 1] = float(row[f"lm_{idx}_y"])
                    landmarks[idx, 2] = float(row[f"lm_{idx}_z"])

                features = extractor.extract(landmarks)
                records.append(
                    {
                        "subject_id": row["subject_id"],
                        "session_id": row["session_id"],
                        "gesture_label": row["gesture_label"],
                        "features": features,
                    }
                )
    return records


def split_by_subject(
    records: list[dict[str, object]],
    val_subjects: set[str] | None = None,
    test_subjects: set[str] | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Chia records thành train/val/test theo `subject_id`."""
    subjects = sorted({str(r["subject_id"]) for r in records})
    if not subjects:
        return {"train": [], "val": [], "test": []}

    if val_subjects is None and test_subjects is None:
        if len(subjects) >= 3:
            test_subjects = {subjects[-1]}
            val_subjects = {subjects[-2]}
        elif len(subjects) == 2:
            test_subjects = {subjects[-1]}
            val_subjects = set()
        else:
            test_subjects = set()
            val_subjects = set()

    val_set = val_subjects or set()
    test_set = test_subjects or set()

    splits: dict[str, list[dict[str, object]]] = {"train": [], "val": [], "test": []}
    for rec in records:
        subj = str(rec["subject_id"])
        if subj in test_set:
            splits["test"].append(rec)
        elif subj in val_set:
            splits["val"].append(rec)
        else:
            splits["train"].append(rec)
    return splits


def write_processed_csv(
    path: Path, records: list[dict[str, object]], feature_names: list[str]
) -> None:
    """Ghi danh sách records đã trích xuất feature ra file CSV."""
    headers = ["subject_id", "session_id", "gesture_label", *feature_names]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for rec in records:
            feats = rec["features"]
            assert isinstance(feats, np.ndarray)
            writer.writerow(
                [rec["subject_id"], rec["session_id"], rec["gesture_label"], *feats.tolist()]
            )


def prepare_gesture_dataset(
    raw_dir: str | Path,
    output_dir: str | Path,
    min_hand_score: float = 0.5,
) -> dict[str, object]:
    """Chạy toàn bộ pipeline tiền xử lý Hand Gesture và lưu `train/val/test.csv`."""
    raw_path = resolve_path(raw_dir)
    out_path = resolve_path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    records = load_raw_gesture_csvs(raw_path, min_hand_score=min_hand_score)
    splits = split_by_subject(records)
    feature_names = GestureFeatureExtractor.get_feature_names()

    summary: dict[str, object] = {"total_samples": len(records), "splits": {}}
    split_summary: dict[str, dict[str, object]] = defaultdict(dict)

    for split_name, split_records in splits.items():
        write_processed_csv(out_path / f"{split_name}.csv", split_records, feature_names)
        class_counts = dict(Counter(str(r["gesture_label"]) for r in split_records))
        subjects = sorted({str(r["subject_id"]) for r in split_records})
        split_summary[split_name] = {
            "count": len(split_records),
            "subjects": subjects,
            "class_distribution": class_counts,
        }

    summary["splits"] = dict(split_summary)
    with (out_path / "data_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chuẩn bị dataset Hand Gesture.")
    parser.add_argument("--input", default="datasets/hand_gesture/raw", help="Thư mục raw CSV.")
    parser.add_argument(
        "--output", default="datasets/hand_gesture/processed", help="Thư mục output CSV."
    )
    parser.add_argument(
        "--min-score", type=float, default=0.5, help="Ngưỡng confidence tối thiểu của bàn tay."
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = prepare_gesture_dataset(args.input, args.output, min_hand_score=args.min_score)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
