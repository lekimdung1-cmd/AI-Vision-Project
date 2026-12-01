"""Gửi cảnh báo sự kiện qua Telegram Bot API bằng thư viện chuẩn Python (không cần cài thêm gói)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading
from typing import Any
import urllib.error
import urllib.request
from uuid import uuid4

_logger = logging.getLogger("ai_vision.telegram")


def _load_dotenv_if_needed(env_path: Path | None = None) -> None:
    """Đọc file `.env` đơn giản nếu biến môi trường chưa được thiết lập."""
    target = env_path or Path(".env")
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


class TelegramNotifier:
    """Gửi tin nhắn (và ảnh minh chứng nếu có) tới Telegram Chat ID."""

    def __init__(
        self,
        bot_token: str | None = None,
        chat_id: str | None = None,
        timeout_sec: float = 5.0,
    ) -> None:
        _load_dotenv_if_needed()
        self.bot_token = (bot_token if bot_token is not None else os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
        self.chat_id = (chat_id if chat_id is not None else os.environ.get("TELEGRAM_CHAT_ID", "")).strip()
        self.timeout_sec = float(timeout_sec)
        self._threads: list[threading.Thread] = []

    @property
    def is_configured(self) -> bool:
        """Trả về True nếu đã có đủ `bot_token` và `chat_id`."""
        return bool(self.bot_token and self.chat_id)

    def send_message(self, text: str) -> bool:
        """Gửi tin nhắn văn bản tới Telegram. Trả về False nếu chưa cấu hình hoặc lỗi mạng."""
        if not self.is_configured:
            return False

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = json.dumps({"chat_id": self.chat_id, "text": text}).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return 200 <= resp.status < 300
        except (urllib.error.URLError, OSError) as exc:
            _logger.warning("Không gửi được Telegram message: %s", exc)
            return False

    def send_photo(self, photo_path: str | Path, caption: str = "") -> bool:
        """Gửi ảnh minh chứng kèm chú thích tới Telegram."""
        if not self.is_configured:
            return False
        img_file = Path(photo_path)
        if not img_file.exists():
            return self.send_message(caption) if caption else False

        boundary = f"----AIVisionBoundary{uuid4().hex}"
        parts: list[bytes] = []
        for field_name, field_val in (("chat_id", self.chat_id), ("caption", caption)):
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'
                f"{field_val}\r\n".encode("utf-8")
            )
        img_bytes = img_file.read_bytes()
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="photo"; filename="{img_file.name}"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n".encode("utf-8")
            + img_bytes
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)

        url = f"https://api.telegram.org/bot{self.bot_token}/sendPhoto"
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return 200 <= resp.status < 300
        except (urllib.error.URLError, OSError) as exc:
            _logger.warning("Không gửi được Telegram message: %s", exc)
            return False

    def notify_event(self, event: Any, async_send: bool = True) -> bool:
        """Định dạng `AlertEvent` thành thông báo Telegram rõ ràng (mặc định chạy nền)."""
        if not self.is_configured:
            return False
        text = (
            f"[AI VISION ALERT] {event.event_type}\n"
            f"- Camera: {event.camera_id}\n"
            f"- Person ID: {event.person_id or 'N/A'}\n"
            f"- Confidence: {event.confidence:.2f}\n"
            f"- Time: {event.timestamp}"
        )
        evidence_path = getattr(event, "evidence_path", None)

        def _dispatch() -> bool:
            if evidence_path:
                return self.send_photo(evidence_path, caption=text)
            return self.send_message(text)

        if async_send:
            self._threads = [t for t in self._threads if t.is_alive()]
            t = threading.Thread(target=_dispatch, daemon=True)
            t.start()
            self._threads.append(t)
            return True
        return _dispatch()

    def flush(self, timeout_sec: float = 5.0) -> None:
        """Chờ các luồng gửi Telegram đang chạy hoàn tất trước khi thoát chương trình."""
        for t in list(self._threads):
            if t.is_alive():
                t.join(timeout=timeout_sec)
        self._threads = [t for t in self._threads if t.is_alive()]
