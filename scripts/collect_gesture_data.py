"""Công cụ thu thập dữ liệu Hand Gesture từ webcam và lưu ra CSV.

Lưu ý:
- Script này cần `opencv-python` và `mediapipe` tại thời điểm chạy thực tế với webcam.
- Trên máy chưa cài MediaPipe/OpenCV, chỉ dùng `--help` hoặc đọc code; việc thu thập
  có thể thực hiện sau khi môi trường thực thi sẵn sàng.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

# Cho phép chạy trực tiếp từ thư mục gốc dự án: python scripts/collect_gesture_data.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import resolve_path


VALID_GESTURES = (
    "OPEN_PALM",
    "FIST",
    "THUMBS_UP",
    "POINTING",
    "OK_SIGN",
    "UNKNOWN",
)


def build_raw_csv_headers() -> list[str]:
    """Tạo danh sách tên cột cho file raw landmark CSV."""
    headers = ["frame_id", "subject_id", "session_id", "gesture_label", "handedness"]
    for idx in range(21):
        headers.extend([f"lm_{idx}_x", f"lm_{idx}_y", f"lm_{idx}_z"])
    headers.extend(["hand_score", "timestamp"])
    return headers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Thu thập Hand Landmarks từ webcam.")
    parser.add_argument("--gesture", required=True, choices=VALID_GESTURES, help="Nhãn cử chỉ.")
    parser.add_argument("--subject", required=True, help="Mã người thực hiện (vd: subject_A).")
    parser.add_argument("--session", default="session_001", help="Mã phiên thu thập.")
    parser.add_argument("--samples", type=int, default=100, help="Số lượng mẫu cần thu.")
    parser.add_argument("--camera", type=int, default=0, help="Chỉ số webcam.")
    parser.add_argument(
        "--model",
        default="models/hand_gesture/hand_landmarker.task",
        help="Đường dẫn tới file model MediaPipe Hand Landmarker (.task).",
    )
    parser.add_argument(
        "--output",
        default="datasets/hand_gesture/raw",
        help="Thư mục gốc lưu dữ liệu raw.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except ImportError as exc:
        print(
            f"[ERROR] Thiếu thư viện thực thi webcam ({exc}). "
            "Cài đặt 'opencv-python' và 'mediapipe>=0.10.14' trong môi trường chạy."
        )
        return 1

    model_path = resolve_path(args.model)
    if not model_path.exists():
        print(f"[ERROR] Không tìm thấy model MediaPipe tại: {model_path}")
        return 1

    out_dir = resolve_path(args.output) / args.subject / args.session
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.gesture}_{args.session}.csv"

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Không mở được webcam index {args.camera}")
        return 1

    collected = 0
    frame_id = 0
    capturing = False

    print("Nhấn 's' để bắt đầu/tạm dừng thu thập, 'q' để thoát.")
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(build_raw_csv_headers())

        while cap.isOpened() and collected < args.samples:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)

            if result.hand_landmarks and capturing:
                hand_lm = result.hand_landmarks[0]
                handedness = (
                    result.handedness[0][0].category_name if result.handedness else "Unknown"
                )
                hand_score = result.handedness[0][0].score if result.handedness else 0.0

                row: list[object] = [
                    frame_id,
                    args.subject,
                    args.session,
                    args.gesture,
                    handedness,
                ]
                for lm in hand_lm:
                    row.extend([lm.x, lm.y, lm.z])
                row.extend([hand_score, datetime.now(timezone.utc).isoformat()])
                writer.writerow(row)
                collected += 1

            status_text = f"{args.gesture} | {collected}/{args.samples} | {'REC' if capturing else 'PAUSED'}"
            cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Collect Hand Gesture Data", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                capturing = not capturing
            elif key == ord("q"):
                break
            frame_id += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Đã lưu {collected} mẫu vào: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
