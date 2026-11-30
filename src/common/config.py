"""Quản lý cấu hình YAML và đường dẫn đa nền tảng (Windows / Ubuntu)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def get_project_root() -> Path:
    """Trả về đường dẫn thư mục gốc của dự án dựa trên vị trí file hiện tại."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path_str: str | Path, base_dir: Path | None = None) -> Path:
    """Chuyển đổi đường dẫn tương đối thành tuyệt đối theo chuẩn OS hiện tại."""
    path = Path(path_str)
    if path.is_absolute():
        return path
    root = base_dir if base_dir is not None else get_project_root()
    return (root / path).resolve()


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Đọc file cấu hình YAML và trả về dictionary.

    Args:
        config_path: Đường dẫn tuyệt đối hoặc tương đối từ thư mục gốc dự án.

    Returns:
        Dictionary chứa nội dung cấu hình.

    Raises:
        FileNotFoundError: Nếu file cấu hình không tồn tại.
        ImportError: Nếu chưa cài đặt PyYAML.
        ValueError: Nếu nội dung YAML không phải dạng mapping (dict).
    """
    resolved = resolve_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {resolved}")

    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "Thiếu thư viện PyYAML. Hãy cài đặt 'pyyaml' trong môi trường thực thi."
        ) from exc

    with resolved.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"File cấu hình phải là YAML mapping (dict): {resolved}")
    return data
