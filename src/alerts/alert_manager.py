"""Quản lý sự kiện và cảnh báo (Alert Manager) độc lập với pipeline AI."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.common.config import resolve_path


@dataclass
class AlertEvent:
    """Cấu trúc chuẩn của một sự kiện cảnh báo trong hệ thống."""

    event_id: str
    event_type: str
    timestamp: str
    camera_id: str
    person_id: str | None
    confidence: float
    status: str = "NEW"
    evidence_path: str | None = None
    event_metadata: dict[str, Any] = field(default_factory=dict)


class AlertManager:
    """Ghi nhận, chống lặp (cooldown) và xuất sự kiện ra JSON/CSV."""

    def __init__(
        self,
        output_dir: str | Path = "outputs/events",
        camera_id: str = "CAM_001",
        cooldown_seconds: float = 30.0,
        notifier: Any | None = None,
        auto_export: bool = False,
    ) -> None:
        self.output_dir = resolve_path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.camera_id = camera_id
        self.cooldown_seconds = float(cooldown_seconds)
        self.notifier = notifier
        self.auto_export = bool(auto_export)
        self._last_alert_time: dict[tuple[str, str | None, str], float] = {}
        self._events: list[AlertEvent] = []

    def can_trigger(
        self,
        event_type: str,
        person_id: str | int | None = None,
        now_monotonic: float | None = None,
    ) -> bool:
        """Kiểm tra sự kiện có đang nằm trong thời gian cooldown hay không."""
        import time

        current = time.monotonic() if now_monotonic is None else float(now_monotonic)
        pid = str(person_id) if person_id is not None else None
        key = (self.camera_id, pid, event_type)
        last_time = self._last_alert_time.get(key)
        if last_time is not None and (current - last_time) < self.cooldown_seconds:
            return False
        return True

    def record_event(
        self,
        event_type: str,
        confidence: float,
        person_id: str | int | None = None,
        status: str = "NEW",
        evidence_path: str | None = None,
        metadata: dict[str, Any] | None = None,
        now_monotonic: float | None = None,
        timestamp_iso: str | None = None,
    ) -> AlertEvent | None:
        """Ghi nhận sự kiện mới nếu không vi phạm cooldown.

        Returns:
            `AlertEvent` nếu được ghi nhận, hoặc `None` nếu bị bỏ qua do cooldown.
        """
        import time

        current = time.monotonic() if now_monotonic is None else float(now_monotonic)
        if not self.can_trigger(event_type, person_id=person_id, now_monotonic=current):
            return None

        pid = str(person_id) if person_id is not None else None
        key = (self.camera_id, pid, event_type)
        self._last_alert_time[key] = current

        ts = timestamp_iso or datetime.now(timezone.utc).astimezone().isoformat()
        event = AlertEvent(
            event_id=str(uuid4()),
            event_type=event_type,
            timestamp=ts,
            camera_id=self.camera_id,
            person_id=pid,
            confidence=float(confidence),
            status=status,
            evidence_path=evidence_path,
            event_metadata=dict(metadata or {}),
        )
        self._events.append(event)
        if self.auto_export:
            self.export_json()
            self.export_csv()
        if self.notifier is not None:
            self.notifier.notify_event(event)
        return event

    def flush(self, timeout_sec: float = 5.0) -> None:
        """Đảm bảo các cảnh báo nền (Telegram) hoàn tất gửi trước khi tắt ứng dụng."""
        if self.notifier is not None and hasattr(self.notifier, "flush"):
            self.notifier.flush(timeout_sec=timeout_sec)

    @property
    def events(self) -> list[AlertEvent]:
        """Danh sách sự kiện đã ghi nhận trong phiên hiện tại."""
        return list(self._events)

    def export_json(self, filename: str = "events.json") -> Path:
        """Xuất toàn bộ sự kiện đã ghi nhận ra file JSON."""
        target = self.output_dir / filename
        payload = [asdict(ev) for ev in self._events]
        with target.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        return target

    def export_csv(self, filename: str = "events.csv") -> Path:
        """Xuất toàn bộ sự kiện đã ghi nhận ra file CSV."""
        target = self.output_dir / filename
        fieldnames = [
            "event_id",
            "event_type",
            "timestamp",
            "camera_id",
            "person_id",
            "confidence",
            "status",
            "evidence_path",
            "event_metadata",
        ]
        with target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for ev in self._events:
                row = asdict(ev)
                row["event_metadata"] = json.dumps(ev.event_metadata, ensure_ascii=False)
                writer.writerow(row)
        return target
