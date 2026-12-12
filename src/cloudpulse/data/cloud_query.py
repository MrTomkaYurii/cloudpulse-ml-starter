"""Cloud-native out-of-core Parquet queries (DuckDB httpfs) & Pandas/Polars/DuckDB benchmark."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path

import duckdb
import matplotlib
import pandas as pd
import polars as pl
from loguru import logger

from cloudpulse.data.loader import download_month_parquet, parquet_url_for_month

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class EngineBenchmarkResult:
    """Wall-clock time and peak Python heap RAM for a full-month analytical aggregation."""

    engine: str
    seconds: float
    peak_ram_mb: float
    rows_processed: int
    speedup_vs_pandas: float


def query_cloud_parquet_summary(
    month: str = "2024-03",
    cache_dir: Path = Path("data/raw"),
) -> pl.DataFrame:
    """Query remote NYC TLC Parquet via DuckDB httpfs (with cached local Parquet fallback)."""
    url = parquet_url_for_month(month)
    logger.info("Running out-of-core DuckDB query against remote Parquet: {}", url)

    def _run_sql(source: str, enable_httpfs: bool) -> pl.DataFrame:
        con = duckdb.connect(":memory:")
        if enable_httpfs:
            con.execute("INSTALL httpfs; LOAD httpfs;")
        sql = f"""
            SELECT
                EXTRACT(HOUR FROM tpep_pickup_datetime)::INT AS pickup_hour,
                COUNT(*) AS trips,
                ROUND(
                    MEDIAN(EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime)) / 60.0),
                    2
                ) AS median_eta_min,
                ROUND(AVG(trip_distance), 2) AS avg_distance_mi
            FROM read_parquet('{source}')
            WHERE trip_distance BETWEEN 0.1 AND 100.0
              AND EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime)) BETWEEN 60 AND 7200
            GROUP BY 1
            ORDER BY 1
        """
        res: pl.DataFrame = con.sql(sql).pl()
        con.close()
        return res

    try:
        return _run_sql(url, enable_httpfs=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("DuckDB httpfs TLS fallback ({}), caching Parquet via Python TLS", exc)
        local_pq = download_month_parquet(month, cache_dir)
        return _run_sql(str(local_pq).replace("\\", "/"), enable_httpfs=False)


def benchmark_data_engines(
    parquet_path: Path,
    figures_dir: Path | None = None,
) -> list[EngineBenchmarkResult]:
    """Benchmark Pandas vs Polars (Lazy) vs DuckDB on identical 3M-row zone-hour aggregation."""
    cols = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "trip_distance",
        "PULocationID",
    ]
    raw_results: list[tuple[str, float, float, int]] = []

    # 1. Pandas (eager in-memory)
    tracemalloc.start()
    t0 = time.perf_counter()
    pdf = pd.read_parquet(parquet_path, columns=cols)
    n_rows = len(pdf)
    pdf["dur"] = (pdf["tpep_dropoff_datetime"] - pdf["tpep_pickup_datetime"]).dt.total_seconds() / 60
    pdf = pdf[(pdf["dur"] >= 1.0) & (pdf["dur"] <= 120.0) & (pdf["trip_distance"] >= 0.1)]
    pdf["hour"] = pdf["tpep_pickup_datetime"].dt.hour
    _ = pdf.groupby(["PULocationID", "hour"], observed=True)["dur"].agg(["count", "mean", "median"])
    t_pd = time.perf_counter() - t0
    _, peak_pd = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del pdf
    raw_results.append(("pandas_eager", t_pd, peak_pd / (1024 * 1024), n_rows))

    # 2. Polars (LazyFrame with predicate + projection pushdown)
    tracemalloc.start()
    t0 = time.perf_counter()
    _ = (
        pl.scan_parquet(parquet_path)
        .select(cols)
        .with_columns(
            (
                (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds() / 60.0
            ).alias("dur"),
            pl.col("tpep_pickup_datetime").dt.hour().alias("hour"),
        )
        .filter((pl.col("dur") >= 1.0) & (pl.col("dur") <= 120.0) & (pl.col("trip_distance") >= 0.1))
        .group_by(["PULocationID", "hour"])
        .agg(
            pl.len().alias("count"),
            pl.col("dur").mean().alias("mean"),
            pl.col("dur").median().alias("median"),
        )
        .collect()
    )
    t_pl = time.perf_counter() - t0
    _, peak_pl = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    raw_results.append(("polars_lazy", t_pl, peak_pl / (1024 * 1024), n_rows))

    # 3. DuckDB (OLAP SQL directly on Parquet)
    tracemalloc.start()
    t0 = time.perf_counter()
    con = duckdb.connect(":memory:")
    p_str = str(parquet_path).replace("\\", "/")
    _ = con.execute(
        f"""
        SELECT
            PULocationID,
            EXTRACT(HOUR FROM tpep_pickup_datetime) AS hour,
            COUNT(*) AS cnt,
            AVG(EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime)) / 60.0) AS mean_d,
            MEDIAN(EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime)) / 60.0) AS med_d
        FROM read_parquet('{p_str}')
        WHERE trip_distance >= 0.1
          AND EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime)) BETWEEN 60 AND 7200
        GROUP BY 1, 2
        """
    ).fetchall()
    con.close()
    t_dk = time.perf_counter() - t0
    _, peak_dk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    raw_results.append(("duckdb_sql", t_dk, peak_dk / (1024 * 1024), n_rows))

    results = [
        EngineBenchmarkResult(
            engine=eng,
            seconds=round(sec, 3),
            peak_ram_mb=round(ram, 2),
            rows_processed=rows,
            speedup_vs_pandas=round(t_pd / max(sec, 1e-6), 2),
        )
        for eng, sec, ram, rows in raw_results
    ]
    if figures_dir is not None:
        _plot_engine_benchmark(results, figures_dir / "v02_engine_benchmark.png")

    for r in results:
        logger.info(
            "Engine {:13s} | {:.3f}s ({:.2f}x vs Pandas) | Peak Python RAM={:.1f} MB",
            r.engine,
            r.seconds,
            r.speedup_vs_pandas,
            r.peak_ram_mb,
        )
    return results


def _plot_engine_benchmark(results: list[EngineBenchmarkResult], out_path: Path) -> None:
    """Render 2-panel comparison of execution time and peak Python heap RAM."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=140)
    names = [r.engine for r in results]
    times = [r.seconds for r in results]
    rams = [r.peak_ram_mb for r in results]
    colors = ["#ef4444", "#2563eb", "#16a34a"]

    bars1 = ax1.bar(names, times, color=colors)
    ax1.set_title("3M-Row Aggregation Time (s) [Lower is better]", fontweight="bold")
    ax1.set_ylabel("Seconds")
    ax1.grid(axis="y", ls="--", alpha=0.4)
    for bar, r in zip(bars1, results, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.03,
            f"{r.seconds:.2f}s ({r.speedup_vs_pandas:.1f}x)",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    bars2 = ax2.bar(names, rams, color=colors)
    ax2.set_title("Peak Python Heap Allocation (MB) [Lower is better]", fontweight="bold")
    ax2.set_ylabel("Peak RAM (MB)")
    ax2.grid(axis="y", ls="--", alpha=0.4)
    for bar, r in zip(bars2, results, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{r.peak_ram_mb:.1f} MB",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
