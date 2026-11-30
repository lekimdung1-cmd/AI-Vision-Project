"""Cấu hình logging tập trung, hỗ trợ console và file xoay vòng (rotating file)."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.common.config import resolve_path


def get_logger(
    name: str,
    level: str = "INFO",
    log_to_file: bool = False,
    log_dir: str | Path = "logs",
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
) -> logging.Logger:
    """Tạo hoặc lấy logger đã cấu hình cho một module.

    Args:
        name: Tên logger (thường truyền `__name__`).
        level: Mức log (`DEBUG`, `INFO`, `WARNING`, `ERROR`).
        log_to_file: Có ghi thêm ra file trong `log_dir` hay không.
        log_dir: Thư mục lưu file log (tương đối từ root nếu không tuyệt đối).
        max_bytes: Dung lượng tối đa mỗi file log trước khi xoay vòng.
        backup_count: Số lượng file log backup giữ lại.
    """
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_to_file:
        resolved_dir = resolve_path(log_dir)
        resolved_dir.mkdir(parents=True, exist_ok=True)
        safe_name = name.replace(".", "_")
        file_handler = RotatingFileHandler(
            resolved_dir / f"{safe_name}.log",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
