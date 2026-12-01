"""Unit tests cho AlertManager (cooldown, JSON và CSV export)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.alerts.alert_manager import AlertManager
from src.alerts.telegram_notifier import TelegramNotifier


def test_alert_manager_cooldown_and_exports(tmp_path: Path) -> None:
    manager = AlertManager(output_dir=tmp_path, camera_id="CAM_TEST", cooldown_seconds=30.0)

    ev1 = manager.record_event(
        event_type="FALL_CONFIRMED",
        confidence=0.91,
        person_id=7,
        metadata={"fused_score": 0.91},
        now_monotonic=100.0,
    )
    assert ev1 is not None

    # Trong thời gian cooldown (< 30s) -> bị bỏ qua
    ev2 = manager.record_event(
        event_type="FALL_CONFIRMED",
        confidence=0.92,
        person_id=7,
        now_monotonic=110.0,
    )
    assert ev2 is None

    # Khác person_id -> vẫn ghi nhận
    ev3 = manager.record_event(
        event_type="FALL_CONFIRMED",
        confidence=0.88,
        person_id=8,
        now_monotonic=112.0,
    )
    assert ev3 is not None

    # Sau cooldown -> ghi nhận lại cho person_id=7
    ev4 = manager.record_event(
        event_type="FALL_CONFIRMED",
        confidence=0.95,
        person_id=7,
        now_monotonic=135.0,
    )
    assert ev4 is not None
    assert len(manager.events) == 3

    json_path = manager.export_json("test_events.json")
    csv_path = manager.export_csv("test_events.csv")

    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded_json) == 3

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3


def test_telegram_notifier_unconfigured_safe() -> None:
    notifier = TelegramNotifier(bot_token="", chat_id="")
    assert not notifier.is_configured
    assert notifier.send_message("test") is False
    notifier.flush(timeout_sec=0.1)


def test_alert_manager_auto_export_writes_immediately(tmp_path: Path) -> None:
    manager = AlertManager(
        output_dir=tmp_path,
        camera_id="CAM_LIVE",
        cooldown_seconds=10.0,
        auto_export=True,
    )
    ev = manager.record_event("EMERGENCY_GESTURE", confidence=0.93, person_id=2, now_monotonic=1.0)
    assert ev is not None
    assert (tmp_path / "events.json").exists()
    assert (tmp_path / "events.csv").exists()
    loaded = json.loads((tmp_path / "events.json").read_text(encoding="utf-8"))
    assert len(loaded) == 1 and loaded[0]["event_type"] == "EMERGENCY_GESTURE"
    manager.flush()
