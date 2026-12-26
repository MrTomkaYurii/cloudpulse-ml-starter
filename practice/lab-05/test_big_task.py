"""Відкриті тести великої задачі ЛР 5. Запуск: uv run pytest practice/lab-05/test_big_task.py"""

import time

from cloudpulse.serving.resilience import ResilientFeatureStore

DEFAULT = {"pu_zone_mean_eta_1h": 12.5}


class FakeDb:
    """База, яку можна сповільнити або вимкнути."""

    def __init__(self) -> None:
        self.calls, self.delay, self.down = 0, 0.0, False

    def __call__(self, zone: int) -> dict[str, float]:
        self.calls += 1
        time.sleep(self.delay)
        if self.down:
            raise ConnectionError("database is down")
        return {"pu_zone_mean_eta_1h": float(zone)}


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


def make(**kw):
    db, clock = FakeDb(), Clock()
    params = {"timeout_ms": 50, "failure_threshold": 3, "recovery_seconds": 10, "max_stale_seconds": 600, **kw}
    return db, clock, ResilientFeatureStore(db, default=DEFAULT, clock=clock, **params)


def test_healthy_database() -> None:
    db, _, store = make()
    got = store.get(132)
    assert (got.features["pu_zone_mean_eta_1h"], got.source, store.state) == (132.0, "fresh", "closed")


def test_slow_database_does_not_hold_the_answer() -> None:
    db, _, store = make()
    db.delay = 0.6
    t0 = time.perf_counter()
    got = store.get(132)
    assert time.perf_counter() - t0 < 0.3
    assert got.source == "default" and got.features == DEFAULT


def test_old_value_is_better_than_default() -> None:
    db, clock, store = make()
    store.get(132)
    db.down = True
    clock.now += 60
    assert store.get(132).source == "stale"
    assert store.get(132).features["pu_zone_mean_eta_1h"] == 132.0
    assert store.get(7).source == "default", "для цієї зони збереженого значення немає"


def test_too_old_value_is_not_used() -> None:
    db, clock, store = make(max_stale_seconds=600)
    store.get(132)
    db.down = True
    clock.now += 601
    assert store.get(132).source == "default"


def test_breaker_stops_calling_dead_database() -> None:
    db, _, store = make()
    db.down = True
    for _ in range(20):
        store.get(132)
    assert db.calls == 3 and store.state == "open"


def test_success_resets_failure_counter() -> None:
    db, _, store = make()
    for _ in range(3):
        db.down = True
        store.get(1)
        store.get(1)
        db.down = False
        store.get(1)
    assert store.state == "closed"


def test_one_probe_after_pause_then_recovery() -> None:
    db, clock, store = make()
    db.down = True
    for _ in range(5):
        store.get(132)
    clock.now += 11
    for _ in range(5):
        store.get(132)
    assert db.calls == 4, "після паузи одна пробна спроба, а не п'ять"
    db.down = False
    clock.now += 11
    assert store.get(132).source == "fresh" and store.state == "closed"
