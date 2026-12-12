"""NYC TLC Yellow Taxi Parquet ingestion and deterministic cleaning."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import polars as pl
from loguru import logger

from cloudpulse.config import DataConfig

NYC_TLC_BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"

# Columns that MUST NEVER be used as model features (only available post-trip!)
FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "tpep_dropoff_datetime",
        "fare_amount",
        "extra",
        "mta_tax",
        "tip_amount",
        "tolls_amount",
        "improvement_surcharge",
        "total_amount",
        "congestion_surcharge",
        "Airport_fee",
        "duration_min",
    }
)


def parquet_url_for_month(month: str) -> str:
    """Return official NYC TLC Yellow Taxi Parquet URL for YYYY-MM."""
    return f"{NYC_TLC_BASE_URL}/yellow_tripdata_{month}.parquet"


def download_month_parquet(month: str, raw_dir: Path) -> Path:
    """Download NYC TLC monthly Parquet file if not already cached locally."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f"yellow_tripdata_{month}.parquet"
    if target.exists() and target.stat().st_size > 0:
        logger.info("Using cached Parquet file: {}", target)
        return target

    url = parquet_url_for_month(month)
    logger.info("Downloading NYC TLC Parquet from {} -> {}", url, target)
    urlretrieve(url, target)
    logger.info("Downloaded {} ({:.2f} MB)", target.name, target.stat().st_size / 1e6)
    return target


def generate_synthetic_trips(
    n_rows: int = 5_000, seed: int = 42, month: str = "2024-01"
) -> pl.DataFrame:
    """Generate realistic synthetic NYC TLC trips for fast deterministic unit tests."""
    rng = np.random.default_rng(seed)
    year, mon = (int(x) for x in month.split("-"))
    base_dt = datetime(year, mon, 1, 0, 0, 0)

    offsets_sec = rng.integers(0, 27 * 86400, size=n_rows)
    pickups = [base_dt + timedelta(seconds=int(s)) for s in offsets_sec]
    hours = np.array([dt.hour for dt in pickups])

    distances = np.round(rng.lognormal(mean=0.8, sigma=0.65, size=n_rows).clip(0.2, 40.0), 2)
    pu_zones = rng.integers(1, 264, size=n_rows)
    do_zones = rng.integers(1, 264, size=n_rows)
    passengers = rng.choice([1, 2, 3, 4], size=n_rows, p=[0.72, 0.18, 0.06, 0.04])

    # Realistic ETA relationship: distance + rush hour congestion + zone factor + noise
    rush_penalty = np.where(
        ((hours >= 8) & (hours <= 10)) | ((hours >= 17) & (hours <= 19)), 5.5, 0.0
    )
    airport_bonus = np.where((pu_zones == 132) | (do_zones == 132), 8.0, 0.0)
    duration_min = (
        3.0 + 3.4 * distances + rush_penalty + airport_bonus + rng.normal(0.0, 2.2, size=n_rows)
    ).clip(1.5, 115.0)

    dropoffs = [
        pu + timedelta(seconds=float(dur * 60.0))
        for pu, dur in zip(pickups, duration_min, strict=True)
    ]
    total_amount = np.round(3.5 + 2.5 * distances + 0.4 * duration_min, 2)

    return pl.DataFrame(
        {
            "tpep_pickup_datetime": pickups,
            "tpep_dropoff_datetime": dropoffs,
            "passenger_count": passengers.astype(np.float64),
            "trip_distance": distances.astype(np.float64),
            "PULocationID": pu_zones.astype(np.int64),
            "DOLocationID": do_zones.astype(np.int64),
            "total_amount": total_amount.astype(np.float64),
        }
    )


def load_and_clean_trips(
    path: Path,
    cfg: DataConfig,
    seed: int = 42,
    include_total_amount: bool = False,
) -> pl.DataFrame:
    """Load NYC TLC Parquet via Polars LazyFrame, compute duration_min, and filter outliers."""
    needed_cols = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "passenger_count",
        "trip_distance",
        "PULocationID",
        "DOLocationID",
    ]
    if include_total_amount:
        needed_cols.append("total_amount")
    lf = (
        pl.scan_parquet(path)
        .select(needed_cols)
        .with_columns(
            (
                (
                    pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")
                ).dt.total_seconds()
                / 60.0
            ).alias("duration_min"),
            pl.col("passenger_count").fill_null(1.0).cast(pl.Float64),
        )
        .filter(
            (pl.col("duration_min") >= cfg.min_duration_min)
            & (pl.col("duration_min") <= cfg.max_duration_min)
            & (pl.col("trip_distance") >= cfg.min_distance_miles)
            & (pl.col("trip_distance") <= cfg.max_distance_miles)
            & pl.col("PULocationID").is_not_null()
            & pl.col("DOLocationID").is_not_null()
        )
        .sort("tpep_pickup_datetime")
    )

    df = lf.collect()
    if cfg.sample_size is not None and df.height > cfg.sample_size:
        df = df.sample(n=cfg.sample_size, seed=seed).sort("tpep_pickup_datetime")

    logger.info("Loaded & cleaned {} rows from {}", df.height, path.name)
    return df
