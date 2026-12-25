"""Свіжі ознаки станцій у базі: один рядок на станцію (лекція 4)."""
from __future__ import annotations

import os
from datetime import UTC, date, datetime

from sqlalchemy import Boolean, Column, Date, DateTime, Engine, Float, Integer, MetaData, Table, create_engine, func, select
from sqlalchemy.dialects import postgresql, sqlite

meta = MetaData()
online = Table(
    "station_online_features",
    meta,
    Column("station_id", Integer, primary_key=True, autoincrement=False),
    Column("is_hub", Boolean, nullable=False),
    Column("avg_duration_7d", Float, nullable=False),
    Column("demand_ratio_24h", Float, nullable=False),
    Column("run_date", Date, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)


def get_engine() -> Engine:
    """Адреса бази приходить зі змінної середовища. Без неї працює локальний файл."""
    engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///bikepulse.db"), pool_pre_ping=True)
    meta.create_all(engine)
    return engine


def upsert(engine: Engine, records: list[dict], run_date: date) -> int:
    """Вставляє нові станції, оновлює наявні. Старіший запуск не затирає новіші дані."""
    now = datetime.now(UTC)
    rows = [{**r, "run_date": run_date, "updated_at": now} for r in records]
    dialect = postgresql if engine.dialect.name == "postgresql" else sqlite
    stmt = dialect.insert(online).values(rows)
    fields = [c.name for c in online.c if not c.primary_key]
    stmt = stmt.on_conflict_do_update(
        index_elements=[online.c.station_id],
        set_={name: stmt.excluded[name] for name in fields},
        where=stmt.excluded.run_date >= online.c.run_date,
    )
    with engine.begin() as conn:  # одна транзакція: або всі 40 рядків, або жодного
        conn.execute(stmt)
        return conn.execute(select(func.count()).select_from(online)).scalar_one()
