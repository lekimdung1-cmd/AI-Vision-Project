"""Tải 1 lần duy nhất file zip `hagrid-sample-30k-384p.zip` (~1 GB) vào /tmp, đọc ảnh trực tiếp từ zip
(không giải nén ra ổ đĩa) để trích xuất 21 Hand Landmarks và xóa zip sau khi xong.

Ưu điểm:
- Chỉ 1 request tải file zip -> KHÔNG bị lỗi HTTP 429 Rate Limit như stream từng ảnh lẻ.
- Tải vào `/tmp` và đọc trực tiếp trong RAM -> không làm đầy ổ đĩa `/`.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
import urllib.request
import zipfile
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

HAGRID_TO_MVP: dict[str, str] = {
    "palm": "OPEN_PALM",
    "fist": "FIST",
    "like": "THUMBS_UP",
    "one": "POINTING",
    "ok": "OK_SIGN",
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
    parser = argparse.ArgumentParser(description="Trích xuất 21 landmarks từ HaGRID sample zip.")
    parser.add_argument("--repo-id", default="cj-mills/hagrid-sample-30k-384p")
    parser.add_argument("--zip-name", default="hagrid-sample-30k-384p.zip")
    parser.add_argument("--max-per-class", type=int, default=250)
    parser.add_argument("--model", default="models/hand_gesture/hand_landmarker.task")
    parser.add_argument("--output", default="datasets/hand_gesture/raw")
    parser.add_argument("--keep-zip", action="store_true", help="Giữ lại file zip sau khi trích xuất.")
    args = parser.parse_args()

    try:
        import cv2
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        print(f"[ERROR] Thiếu thư viện ({exc}). Chạy: pip install mediapipe huggingface_hub")
        return 1

    model_path = ensure_landmarker_model(resolve_path(args.model))
    detector = HandLandmarkerWrapper(model_path=model_path, num_hands=1, min_detection_confidence=0.5)

    tmp_dir = Path("/tmp/hagrid_dl") if Path("/tmp").exists() else resolve_path("tmp_hagrid")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"Đang tải {args.zip_name} (~1.0 GB) vào {tmp_dir} (1 request, không bị 429)...")
    zip_path = Path(
        hf_hub_download(
            repo_id=args.repo_id,
            filename=args.zip_name,
            repo_type="dataset",
            local_dir=str(tmp_dir),
        )
    )

    counts: Counter[str] = Counter()
    target_classes = {"OPEN_PALM", "FIST", "THUMBS_UP", "POINTING", "OK_SIGN", "UNKNOWN"}
    rows_by_subject: dict[str, list[list[object]]] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.namelist() if m.lower().endswith((".jpg", ".jpeg", ".png"))]
        for idx, member in enumerate(members):
            if all(counts[c] >= args.max_per_class for c in target_classes):
                break

            parts = Path(member).parts
            folder_name = parts[-2].lower() if len(parts) >= 2 else ""
            raw_cls = folder_name.replace("train_val_", "")
            mvp_label = HAGRID_TO_MVP.get(raw_cls)
            if mvp_label is None or counts[mvp_label] >= args.max_per_class:
                continue

            img_bytes = zf.read(member)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                continue

            hands = detector.detect(bgr)
            if not hands:
                continue
            hand = hands[0]

            subj_id = f"hagrid_s{counts[mvp_label] % 5}"
            row: list[object] = [idx, subj_id, "hagrid_001", mvp_label, hand.handedness]
            for x, y, z in hand.landmarks:
                row.extend([float(x), float(y), float(z)])
            row.extend([float(hand.score), datetime.now(timezone.utc).isoformat()])

            rows_by_subject.setdefault(subj_id, []).append(row)
            counts[mvp_label] += 1
            if sum(counts.values()) % 100 == 0:
                print(f"Đã trích xuất: {dict(counts)}")

    out_root = resolve_path(args.output)
    headers = build_raw_headers()
    for subj_id, rows in rows_by_subject.items():
        subj_dir = out_root / subj_id / "hagrid_001"
        subj_dir.mkdir(parents=True, exist_ok=True)
        csv_path = subj_dir / "hagrid_landmarks.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            writer.writerows(rows)

    if not args.keep_zip and zip_path.exists():
        zip_path.unlink()
        print(f"Đã xóa file tạm {zip_path} để giải phóng bộ nhớ.")

    print(f"Hoàn tất! Tổng mẫu thu được: {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
