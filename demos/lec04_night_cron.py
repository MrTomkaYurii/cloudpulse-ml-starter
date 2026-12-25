"""Лекція 4, історія: нічний скрипт упав посередині, і його запустили ще раз."""
from __future__ import annotations

from datetime import date

from sqlalchemy import Column, Float, Integer, MetaData, Table, func, insert, select

from bikepulse.online_store import get_engine, online, upsert
from bikepulse.training import clean, load_trips, station_features

RUN = date(2026, 3, 22)
meta = MetaData()
naive = Table("station_features_naive", meta, Column("station_id", Integer), Column("avg_duration_7d", Float))


def night_script(engine, records: list[dict], crash_after: int | None = None) -> None:
    """Так пишуть спочатку: рядок за рядком, кожен зберігається окремо."""
    for i, r in enumerate(records):
        if i == crash_after:
            raise ConnectionError("база не відповідає")
        with engine.begin() as conn:
            conn.execute(insert(naive).values(station_id=r["station_id"], avg_duration_7d=r["avg_duration_7d"]))


def counts(engine) -> str:
    with engine.connect() as conn:
        rows = conn.execute(select(func.count()).select_from(naive)).scalar_one()
        uniq = conn.execute(select(func.count(func.distinct(naive.c.station_id)))).scalar_one()
    return f"рядків {rows}, різних станцій {uniq}, зайвих {rows - uniq}"


def main() -> None:
    engine = get_engine()
    meta.drop_all(engine)
    meta.create_all(engine)
    records = station_features(clean(load_trips(RUN)), RUN)
    print(f"Станцій у розрахунку: {len(records)}")
    try:
        night_script(engine, records, crash_after=25)
    except ConnectionError as e:
        print(f"03:00  скрипт упав: {e}. У таблиці {counts(engine)}")
    night_script(engine, records)
    print(f"08:30  запустили ще раз. У таблиці {counts(engine)}")
    with engine.begin() as conn:
        conn.execute(online.delete())
    print(f"Той самий запис через UPSERT: перший запуск {upsert(engine, records, RUN)} рядків, другий {upsert(engine, records, RUN)}")


if __name__ == "__main__":
    main()
