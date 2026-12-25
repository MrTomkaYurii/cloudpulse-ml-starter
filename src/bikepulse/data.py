"""Deterministic BikePulse urban mobility dataset generator with realistic defects (Lecture 01)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_bikepulse_trips(n_rows: int = 12_000, seed: int = 42, inject_defects: bool = True) -> pd.DataFrame:
    """Generate realistic hourly urban bike trips across 30 days with rush hours, weather, and optional defects."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-03-01", periods=n_rows, freq="3min")
    hour = timestamps.hour.to_numpy()
    dow = timestamps.dayofweek.to_numpy()
    is_weekend = (dow >= 5).astype(float)
    station_id = rng.integers(1, 41, size=n_rows)
    is_hub = np.isin(station_id, [1, 2, 3, 4]).astype(float)  # Central railway / university hubs
    distance_km = np.clip(rng.lognormal(mean=1.0, sigma=0.55, size=n_rows), 0.3, 18.0)
    temp_c = 12.0 + 7.0 * np.sin(2 * np.pi * hour / 24.0) + rng.normal(0, 2.0, size=n_rows)
    rush = (((hour >= 8) & (hour <= 10)) | ((hour >= 17) & (hour <= 19))).astype(float)

    # True duration (min) with slight time trend (concept/seasonal shift in last week)
    day_trend = np.linspace(0.0, 2.2, n_rows)
    duration_min = (
        3.2
        + 3.6 * distance_km
        + 2.8 * rush
        + 3.5 * is_hub
        + 1.4 * is_weekend
        - 0.08 * temp_c
        + day_trend
        + rng.normal(0, 1.8, size=n_rows)
    )
    duration_min = np.clip(duration_min, 1.5, 85.0)
    # Post-trip billing fee (classic Target Leakage column!)
    total_fee_uah = 10.0 + 1.5 * duration_min + rng.normal(0, 0.3, size=n_rows)

    df = pd.DataFrame({
        "pickup_ts": timestamps,
        "station_id": station_id,
        "is_hub": is_hub,
        "distance_km": np.round(distance_km, 3),
        "hour": hour,
        "is_weekend": is_weekend,
        "temp_c": np.round(temp_c, 2),
        "total_fee_uah": np.round(total_fee_uah, 2),
        "duration_min": np.round(duration_min, 3),
    })

    if inject_defects:
        bad_idx = rng.choice(n_rows, size=int(0.015 * n_rows), replace=False)
        df.loc[bad_idx[: len(bad_idx) // 2], "duration_min"] = 240.0  # Unreturned bike outlier
        df.loc[bad_idx[len(bad_idx) // 2 :], "distance_km"] = -0.5    # GPS sensor glitch
    return df
