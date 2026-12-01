"""Kiểm tra môi trường phát triển cục bộ hoặc server cho AI Vision System.

Script này không thay đổi hệ thống; chỉ đọc thông tin Python, GPU/CUDA và
các thư viện cốt lõi để xác nhận tính tương thích trước khi huấn luyện hoặc inference.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import platform
import sys
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CORE_PACKAGES = [
    "torch",
    "torchvision",
    "cv2",
    "ultralytics",
    "mediapipe",
    "sklearn",
    "numpy",
    "scipy",
    "pandas",
    "yaml",
    "joblib",
    "streamlit",
    "pytest",
]

REQUIRED_FILES = [
    "configs/system_config.yaml",
    "configs/fall_config.yaml",
    "configs/gesture_config.yaml",
    "models/fall_detection/fall_rf.pkl",
    "models/fall_detection/fall_stgcn.pth",
    "models/hand_gesture/gesture_rf.pkl",
    "models/hand_gesture/label_encoder.pkl",
    "models/hand_gesture/hand_landmarker.task",
]


def check_package(module_name: str) -> tuple[bool, Optional[str]]:
    """Kiểm tra một Python package đã cài đặt hay chưa và lấy version."""
    try:
        mod = importlib.import_module(module_name)
        version = getattr(mod, "__version__", "unknown")
        return True, str(version)
    except Exception as exc:
        return False, str(exc)


def main() -> int:
    """Chạy kiểm tra toàn bộ môi trường và in báo cáo ra terminal."""
    print("=" * 60)
    print("  AI Vision System - Environment Audit")
    print("=" * 60)
    print(f"OS           : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"Executable   : {sys.executable}")
    print("-" * 60)

    missing_count = 0
    for pkg in CORE_PACKAGES:
        ok, info = check_package(pkg)
        status = "OK" if ok else "MISSING"
        print(f"[{status:7}] {pkg:14} -> {info}")
        if not ok:
            missing_count += 1

    print("-" * 60)
    torch_ok, _ = check_package("torch")
    if torch_ok:
        import torch

        cuda_avail = torch.cuda.is_available()
        print(f"PyTorch CUDA built : {torch.version.cuda}")
        print(f"CUDA available     : {cuda_avail}")
        if cuda_avail:
            count = torch.cuda.device_count()
            print(f"GPU count          : {count}")
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                vram_gb = props.total_memory / (1024 ** 3)
                print(f"  GPU {idx}: {props.name} ({vram_gb:.2f} GB VRAM)")
        else:
            print("WARNING: PyTorch chưa nhận GPU CUDA.")
    else:
        print("PyTorch chưa được cài đặt trong môi trường hiện tại.")

    print("-" * 60)
    missing_files = 0
    for rel in REQUIRED_FILES:
        p = PROJECT_ROOT / rel
        if p.exists():
            size_kb = p.stat().st_size / 1024.0
            print(f"[OK     ] {rel:42} ({size_kb:7.1f} KB)")
        else:
            print(f"[MISSING] {rel:42}")
            missing_files += 1

    tg_ready = bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"))
    print(f"[{'OK     ' if tg_ready else 'OPT    '}] Telegram env (TELEGRAM_BOT_TOKEN/CHAT_ID) -> {'configured' if tg_ready else 'chưa cấu hình'}")
    print("=" * 60)
    return 0 if (missing_count == 0 and missing_files == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
