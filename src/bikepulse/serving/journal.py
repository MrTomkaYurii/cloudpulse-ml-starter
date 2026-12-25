"""Журнал прогнозів: два способи писати його після відповіді (лекції 5 і 6)."""
from __future__ import annotations

import logging
import queue
import threading
from datetime import UTC, datetime

from sqlalchemy import Column, DateTime, Engine, Float, Integer, MetaData, String, Table, insert
from sqlalchemy.exc import OperationalError

log = logging.getLogger("bikepulse.journal")
meta = MetaData()
predictions = Table(
    "prediction_log", meta,
    Column("request_id", String(32), primary_key=True),
    Column("ts", DateTime(timezone=True), nullable=False),
    Column("client_id", String(64), nullable=False, index=True),
    Column("station_id", Integer), Column("distance_km", Float), Column("hour", Integer),
    Column("is_weekend", Integer), Column("temp_c", Float),
    Column("mode", String(10)), Column("assigned", String(12)), Column("served", String(12)),
    Column("eta_min", Float), Column("shadow_eta_min", Float),
    Column("model_ms", Float), Column("shadow_ms", Float),
    Column("features_from", String(10)), Column("error", String(200)),
)
rides = Table(
    "ride_result", meta,
    Column("request_id", String(32), primary_key=True),
    Column("actual_min", Float, nullable=False),
)


class Journal:
    """write() пише один рядок одразу. put() лише кладе в чергу, пише окремий потік пачками."""

    def __init__(self, engine: Engine, size: int = 10_000, batch: int = 200) -> None:
        self.engine, self.batch, self.dropped = engine, batch, 0
        self.q: queue.Queue[dict | None] = queue.Queue(maxsize=size)
        self.thread = threading.Thread(target=self.run, daemon=True, name="journal")

    def write(self, row: dict) -> None:
        with self.engine.begin() as conn:
            conn.execute(insert(predictions), [{**row, "ts": datetime.now(UTC)}])

    def put(self, row: dict) -> None:
        try:
            self.q.put_nowait({**row, "ts": datetime.now(UTC)})
        except queue.Full:  # база довго мовчить: губимо запис, а не відповідь
            self.dropped += 1

    def run(self) -> None:
        while (first := self.q.get()) is not None:
            rows = [first]
            while len(rows) < self.batch and not self.q.empty():
                if (row := self.q.get()) is None:
                    self.q.put(None)
                    break
                rows.append(row)
            self.save(rows)

    def save(self, rows: list[dict]) -> None:
        """Пачка не пройшла? Ділимо навпіл, доки не лишиться сам зіпсований рядок."""
        try:
            with self.engine.begin() as conn:
                conn.execute(insert(predictions), rows)
        except OperationalError as exc:  # бази немає: ділити марно
            self.lose(rows, exc)
        except Exception as exc:
            if len(rows) == 1:
                return self.lose(rows, exc)
            half = len(rows) // 2
            self.save(rows[:half])
            self.save(rows[half:])

    def lose(self, rows: list[dict], exc: Exception) -> None:
        self.dropped += len(rows)
        log.warning("Втрачено %d записів журналу: %s", len(rows), type(exc).__name__)

    def close(self) -> None:
        """Перед зупинкою дописуємо все, що лишилося в черзі."""
        self.q.put(None)
        self.thread.join(timeout=8)
