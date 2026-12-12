"""Mathematical proof tests for zero Temporal Data Leakage in Point-in-Time features (v0.2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from cloudpulse.data.loader import generate_synthetic_trips
from cloudpulse.features.pit_pipeline import (
    PIT_EXTRA_FEATURES,
    build_pit_dataframe,
    export_online_zone_features,
    run_pit_ablation_study,
)


def _add_duration(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        ((pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds() / 60.0).alias(
            "duration_min"
        )
    )


def test_zero_temporal_leakage_from_future_targets() -> None:
    """Mutating future targets (t > t0) MUST NOT change ANY PIT feature for events at t <= t0."""
    df_orig = _add_duration(generate_synthetic_trips(n_rows=1_500, seed=42, month="2024-01")).sort(
        "tpep_pickup_datetime"
    )
    cutoff_dt = df_orig["tpep_pickup_datetime"][750]

    # Corrupt ALL target durations strictly AFTER cutoff_dt by +500 minutes!
    df_future_mutated = df_orig.with_columns(
        pl.when(pl.col("tpep_pickup_datetime") > cutoff_dt)
        .then(pl.col("duration_min") + 500.0)
        .otherwise(pl.col("duration_min"))
        .alias("duration_min")
    )

    pit_orig = build_pit_dataframe(df_orig, global_prior_eta=12.0)
    pit_mut = build_pit_dataframe(df_future_mutated, global_prior_eta=12.0)

    past_orig = pit_orig.filter(pl.col("tpep_pickup_datetime") <= cutoff_dt)
    past_mut = pit_mut.filter(pl.col("tpep_pickup_datetime") <= cutoff_dt)

    for col in PIT_EXTRA_FEATURES:
        diff = np.abs(past_orig[col].to_numpy() - past_mut[col].to_numpy()).max()
        assert diff < 1e-6, f"TEMPORAL LEAKAGE detected in '{col}': max_diff={diff}"


def test_online_zone_features_export_and_ablation(tmp_path: Path) -> None:
    df_tr = _add_duration(generate_synthetic_trips(n_rows=1_200, seed=42, month="2024-01"))
    df_va = _add_duration(generate_synthetic_trips(n_rows=800, seed=43, month="2024-02"))

    pit_tr = build_pit_dataframe(df_tr, global_prior_eta=12.0)
    online_path = export_online_zone_features(pit_tr, tmp_path / "zone_online_features.parquet")
    assert online_path.exists()
    online_df = pl.read_parquet(online_path)
    assert online_df.height > 100
    assert "pu_zone_mean_eta_1h" in online_df.columns

    comp = run_pit_ablation_study(df_tr, df_va, seed=42, figures_dir=tmp_path / "figs")
    assert comp.v01_rmse > 0
    assert comp.v02_rmse > 0
    assert (tmp_path / "figs" / "v02_pit_ablation.png").exists()
