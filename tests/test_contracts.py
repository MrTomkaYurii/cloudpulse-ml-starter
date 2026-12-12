"""Tests for Pandera Data Contracts, Quarantine DLQ, and Circuit Breaker (v0.2)."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cloudpulse.data.loader import generate_synthetic_trips
from cloudpulse.data.validator import DataContractViolationError, validate_and_quarantine


def test_valid_dataset_passes_pandera_contract(tmp_path: Path) -> None:
    df = generate_synthetic_trips(n_rows=1_000, seed=42, month="2024-01")
    clean, report = validate_and_quarantine(
        df,
        dataset_name="synth_clean",
        quarantine_dir=tmp_path / "quarantine",
        max_reject_ratio=0.15,
    )
    assert clean.height > 900
    assert not report.circuit_breaker_tripped
    assert (tmp_path / "quarantine" / "synth_clean_validation_report.json").exists()


def test_corrupted_batch_trips_circuit_breaker(tmp_path: Path) -> None:
    df = generate_synthetic_trips(n_rows=200, seed=42, month="2024-01")
    # Inject 30% negative distances (should trip max_reject_ratio=0.15)
    corrupted = (
        df.with_row_index("_i")
        .with_columns(
            pl.when(pl.col("_i") < 60)
            .then(pl.lit(-5.0))
            .otherwise(pl.col("trip_distance"))
            .alias("trip_distance")
        )
        .drop("_i")
    )

    with pytest.raises(DataContractViolationError, match="Circuit Breaker TRIPPED"):
        validate_and_quarantine(
            corrupted,
            dataset_name="synth_corrupted",
            quarantine_dir=tmp_path / "quarantine",
            max_reject_ratio=0.15,
            figures_dir=tmp_path / "figs",
        )
    assert (tmp_path / "quarantine" / "synth_corrupted_rejected.parquet").exists()
    assert (tmp_path / "figs" / "v02_quarantine_breakdown.png").exists()
