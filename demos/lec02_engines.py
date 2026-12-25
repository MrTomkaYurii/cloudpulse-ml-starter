"""Лекція 2: Pandas, Polars і DuckDB на різних обсягах; CSV проти Parquet.

uv run python demos/lec02_engines.py                    # дані BikePulse
uv run python demos/lec02_engines.py шлях/до/taxi.parquet  # ще й файл NYC TLC
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

SIZES = (1_000, 10_000, 150_000, 1_000_000, 10_000_000)


def timed(fn, n: int = 9) -> tuple[float, float]:
    """Перший виклик і медіана решти, мс."""
    out = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t) * 1000)
    return out[0], float(np.median(out[1:]))


def child_memory(engine: str, n: int) -> dict:
    """Окремий процес: групування таблиці з n рядків, що вже лежить у пам'яті."""
    rng = np.random.default_rng(42)
    data = {
        "station_id": rng.integers(1, 41, n),
        "duration_min": rng.normal(16, 5, n),
    }
    if engine == "pandas":
        import pandas as pd

        df = pd.DataFrame(data)
        first, med = timed(
            lambda: df.groupby("station_id")["duration_min"].agg(["mean", "size"])
        )
    else:
        import polars as pl

        lf = pl.DataFrame(data).lazy()
        first, med = timed(
            lambda: (
                lf.group_by("station_id")
                .agg(pl.col("duration_min").mean(), pl.len())
                .collect()
            )
        )
    return {"first": first, "med": med}


def child_file(engine: str, path: str) -> dict:
    """Окремий процес: фільтр і групування просто з Parquet; пік пам'яті понад імпорт."""
    import duckdb
    import pandas as pd
    import polars as pl
    import psutil

    ok = (pl.col("trip_distance") > 0) & (pl.col("trip_distance") < 100)
    agg = ("trip_distance", "mean")

    def pandas_all(columns=None):
        d = pd.read_parquet(path, columns=columns)
        d = d[(d["trip_distance"] > 0) & (d["trip_distance"] < 100)]
        return d.groupby("PULocationID").agg(n=("trip_distance", "size"), a=agg)

    jobs = {
        "pandas": pandas_all,
        "pandas columns=": lambda: pandas_all(["PULocationID", "trip_distance"]),
        "polars": lambda: (
            pl.scan_parquet(path)
            .filter(ok)
            .group_by("PULocationID")
            .agg(pl.len(), pl.col("trip_distance").mean())
            .collect()
        ),
        "duckdb": lambda: duckdb.execute(
            f"SELECT PULocationID, count(*), avg(trip_distance) FROM '{path}' "
            "WHERE trip_distance > 0 AND trip_distance < 100 GROUP BY 1"
        ).fetchall(),
    }
    proc, peak, stop = psutil.Process(), [0], threading.Event()
    base = proc.memory_info().rss

    def watch() -> None:
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.002)

    th = threading.Thread(target=watch)
    th.start()
    first, _ = timed(jobs[engine], 1)
    ram = (peak[0] - base) / 1e6
    _, med = timed(jobs[engine])
    stop.set()
    th.join()
    return {"first": first, "med": med, "ram_mb": ram}


def child(*args: str) -> dict:
    out = subprocess.run(
        [sys.executable, __file__, *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def formats() -> dict:
    import polars as pl

    from bikepulse.contracts import make_raw_trips

    df = make_raw_trips()
    with tempfile.TemporaryDirectory() as tmp:
        csv, pq = Path(tmp) / "t.csv", Path(tmp) / "t.parquet"
        df.write_csv(csv)
        df.write_parquet(pq)
        return {
            "csv_mb": csv.stat().st_size / 1e6,
            "pq_mb": pq.stat().st_size / 1e6,
            "csv_ms": timed(lambda: pl.read_csv(csv)["duration_min"].mean())[1],
            "pq_ms": timed(
                lambda: pl.read_parquet(pq, columns=["duration_min"])[
                    "duration_min"
                ].mean()
            )[1],
        }


def main() -> None:
    res: dict = {"formats": formats(), "sizes": {}, "file": {}}
    f = res["formats"]
    print(
        f"CSV {f['csv_mb']:.2f} МБ, {f['csv_ms']:.1f} мс | "
        f"Parquet {f['pq_mb']:.2f} МБ, {f['pq_ms']:.1f} мс"
    )
    print(
        "Рядків      Pandas: перший / типовий, мс    Polars: перший / типовий, мс"
    )
    for n in SIZES:
        a, b = child("--mem", "pandas", str(n)), child("--mem", "polars", str(n))
        res["sizes"][n] = (a, b)
        print(
            f"{n:>10,}  {a['first']:9.2f} / {a['med']:8.2f} "
            f"           {b['first']:9.2f} / {b['med']:8.2f}"
        )
    if len(sys.argv) > 1:
        print("Файл Parquet      перший, мс   типовий, мс   пік пам'яті, МБ")
        for e in ("pandas", "pandas columns=", "polars", "duckdb"):
            r = res["file"][e] = child("--file", e, sys.argv[1])
            print(
                f"{e:16s} {r['first']:10.0f} {r['med']:12.0f} {r['ram_mb']:14.0f}"
            )


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "--mem":
        print(json.dumps(child_memory(sys.argv[2], int(sys.argv[3]))))
    elif len(sys.argv) > 3 and sys.argv[1] == "--file":
        print(json.dumps(child_file(sys.argv[2], sys.argv[3])))
    else:
        main()
