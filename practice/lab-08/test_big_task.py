"""Відкриті тести великої задачі ЛР 8. Запуск: uv run pytest practice/lab-08/test_big_task.py"""

import pytest

from cloudpulse.monitoring.drift_monitor import DriftMonitor


def play(values: list[float], rows: list[int] | None = None, **kw: float) -> list[tuple[str, int]]:
    """Подати щоденні PSI однієї ознаки, повернути події як (вид, день)."""
    params = {"open_threshold": 0.25, "close_threshold": 0.10, "confirm": 2, "cooldown_days": 7, "min_rows": 200, **kw}
    monitor = DriftMonitor(**params)
    out = []
    for day, value in enumerate(values, start=1):
        n = rows[day - 1] if rows else 1000
        out += [(e.kind, e.day) for e in monitor.update(day, {"trip_distance": value}, rows=n)]
    return out


def test_quiet_month_has_no_events() -> None:
    assert play([0.02, 0.05, 0.08, 0.12, 0.20, 0.24] * 5) == []


def test_single_spike_is_ignored() -> None:
    assert play([0.02, 0.9, 0.02, 0.9, 0.02]) == []


def test_real_drift_opens_once_and_asks_for_retraining() -> None:
    assert play([0.02, 0.4, 0.4, 0.4, 0.4]) == [("opened", 3), ("retrain", 3)]


def test_retraining_is_not_repeated_during_pause() -> None:
    events = play([0.4] * 17)
    assert [d for kind, d in events if kind == "retrain"] == [2, 9, 16]
    assert [d for kind, d in events if kind == "opened"] == [2]


def test_value_between_thresholds_does_not_flicker() -> None:
    events = play([0.4, 0.4, 0.2, 0.26, 0.2, 0.15, 0.24, 0.05, 0.05])
    assert [e for e in events if e[0] != "retrain"] == [("opened", 2), ("closed", 9)]


def test_pause_survives_closing_and_reopening() -> None:
    events = play([0.4, 0.4, 0.01, 0.01, 0.4, 0.4, 0.4])
    assert [d for kind, d in events if kind == "opened"] == [2, 6]
    assert [d for kind, d in events if kind == "retrain"] == [2], "нове перенавчання не раніше ніж через 7 днів"


def test_day_with_few_trips_is_skipped() -> None:
    """Збій завантаження: 30 рядків. Такий день не вмикає тривогу і не скидає підтвердження."""
    assert play([0.02, 0.9, 0.9, 0.02], rows=[1000, 30, 30, 1000]) == []
    assert ("opened", 3) in play([0.4, 0.01, 0.4], rows=[1000, 30, 1000])


def test_event_names_guilty_features() -> None:
    m = DriftMonitor(confirm=1)
    events = m.update(1, {"trip_distance": 0.5, "pickup_hour": 0.01, "PULocationID": 0.3}, rows=1000)
    assert set(events[0].features) == {"trip_distance", "PULocationID"}


def test_wrong_settings_are_rejected() -> None:
    with pytest.raises(ValueError):
        DriftMonitor(open_threshold=0.1, close_threshold=0.2)
