"""CLI entry point cho AI Vision System."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alerts.telegram_notifier import _load_dotenv_if_needed
from src.app.pipeline import VisionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Vision System - Fall Detection & Hand Gesture")
    parser.add_argument(
        "--input",
        default=None,
        help="Đường dẫn file video, chỉ số webcam (vd: 0), hoặc RTSP URL (mặc định đọc RTSP_URL/.env hoặc system_config.yaml).",
    )
    parser.add_argument(
        "--mode",
        default="both",
        choices=("fall", "gesture", "both"),
        help="Chọn module thực thi.",
    )
    parser.add_argument("--system-config", default="configs/system_config.yaml")
    parser.add_argument("--fall-config", default="configs/fall_config.yaml")
    parser.add_argument("--gesture-config", default="configs/gesture_config.yaml")
    parser.add_argument("--save-video", default=None, help="Đường dẫn lưu video kết quả.")
    parser.add_argument("--no-display", action="store_true", help="Tắt cửa sổ hiển thị (headless).")
    return parser.parse_args()


def main() -> int:
    _load_dotenv_if_needed()
    args = parse_args()
    pipeline = VisionPipeline(
        mode=args.mode,
        system_config_path=args.system_config,
        fall_config_path=args.fall_config,
        gesture_config_path=args.gesture_config,
    )
    cam_cfg = pipeline.sys_cfg.get("camera", {})
    source = (
        args.input
        or os.environ.get("RTSP_URL", "").strip()
        or str(cam_cfg.get("rtsp_url", "")).strip()
        or str(cam_cfg.get("default_index", 0))
    )
    summary = pipeline.run(
        source=source,
        display=not args.no_display,
        save_video_path=args.save_video,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
