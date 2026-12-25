"""Ознаки станцій у пам'яті: запит користувача ніколи не чекає на базу (лекція 5)."""
from __future__ import annotations

import logging
import threading
import time

from sqlalchemy import Engine, text

log = logging.getLogger("bikepulse.stations")
SQL = text("SELECT station_id, is_hub FROM station_online_features")


class Stations:
    """Знімок таблиці, який окремий потік оновлює раз на refresh секунд."""

    def __init__(self, engine: Engine, refresh: float = 60.0, max_age: float = 3600.0) -> None:
        self.engine, self.refresh, self.max_age = engine, refresh, max_age
        self.rows: dict[int, bool] = {}
        self.loaded_at = float("-inf")
        self.stop = threading.Event()

    def load(self) -> bool:
        try:
            with self.engine.connect() as conn:
                rows = {int(s): bool(h) for s, h in conn.execute(SQL)}
        except Exception as exc:  # база може впасти як завгодно, сервіс має жити
            log.warning("Ознаки не оновлено: %s", type(exc).__name__)
            return False
        self.rows, self.loaded_at = rows, time.monotonic()
        return True

    def run(self) -> None:
        while not self.stop.wait(self.refresh):
            self.load()

    def get(self, station_id: int) -> tuple[bool, str]:
        """Повертає ознаку й чесно каже, звідки вона."""
        age = time.monotonic() - self.loaded_at
        if station_id not in self.rows or age > self.max_age:
            return False, "default"
        return self.rows[station_id], "fresh" if age < 2 * self.refresh else "stale"
