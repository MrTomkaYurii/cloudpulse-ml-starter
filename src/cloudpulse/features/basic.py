"""Leakage-free baseline feature extraction (v0.1)."""

from __future__ import annotations

import numpy as np
import polars as pl

from cloudpulse.data.loader import FORBIDDEN_LEAKAGE_COLUMNS

TARGET_COLUMN = "duration_min"

BASIC_FEATURE_COLUMNS: list[str] = [
    "trip_distance",
    "PULocationID",
    "DOLocationID",
    "passenger_count",
    "pickup_hour",
    "pickup_dayofweek",
    "is_weekend",
    "hour_sin",
    "hour_cos",
]


def build_basic_features(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract strictly pre-trip features available at pickup time (zero target leakage)."""
    enriched = df.with_columns(
        pl.col("tpep_pickup_datetime").dt.hour().alias("pickup_hour"),
        pl.col("tpep_pickup_datetime").dt.weekday().alias("pickup_dayofweek"),
    ).with_columns(
        (pl.col("pickup_dayofweek") >= 6).cast(pl.Int8).alias("is_weekend"),
        (2.0 * np.pi * pl.col("pickup_hour") / 24.0).sin().alias("hour_sin"),
        (2.0 * np.pi * pl.col("pickup_hour") / 24.0).cos().alias("hour_cos"),
    )

    leaked = set(BASIC_FEATURE_COLUMNS).intersection(FORBIDDEN_LEAKAGE_COLUMNS)
    if leaked:
        raise RuntimeError(f"Target leakage detected in feature list: {sorted(leaked)}")

    x_mat = enriched.select(BASIC_FEATURE_COLUMNS).to_numpy().astype(np.float32)
    y_vec = enriched.select(TARGET_COLUMN).to_numpy().ravel().astype(np.float32)
    return x_mat, y_vec, list(BASIC_FEATURE_COLUMNS)
