"""Tests for Statistical Promotion Gate (4 gates) and Online Feature Store upsert (v0.4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from sqlalchemy import create_engine, text

from cloudpulse.data.loader import generate_synthetic_trips
from cloudpulse.evaluation.promotion_gate import GatePolicy, evaluate_promotion_gate
from cloudpulse.features.pit_pipeline import build_pit_dataframe, export_online_zone_features
from cloudpulse.pipelines.ct_pipeline import materialize_online_features


def _make_df() -> pl.DataFrame:
    df = generate_synthetic_trips(n_rows=800, seed=42, month="2024-03")
    return df.with_columns(
        ((pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds() / 60.0).alias(
            "duration_min"
        )
    )


def test_promotion_gate_approves_strictly_better_challenger(tmp_path: Path) -> None:
    df = _make_df()
    rng = np.random.default_rng(42)
    y_true = df["duration_min"].to_numpy().astype(np.float32)
    pred_champ = y_true + rng.normal(0.0, 4.0, size=len(y_true)).astype(np.float32)
    pred_chall = y_true + rng.normal(0.0, 2.5, size=len(y_true)).astype(np.float32)

    dec = evaluate_promotion_gate(
        y_true=y_true,
        pred_champ=pred_champ,
        pred_chall=pred_chall,
        df_oot=df,
        challenger_conformal_coverage=0.90,
        challenger_p95_ms=5.0,
        policy=GatePolicy(n_bootstrap=100),
        figures_dir=tmp_path,
    )
    assert dec.approved is True
    assert dec.p_value < 0.05
    assert (tmp_path / "v04_promotion_gate.png").exists()


def test_promotion_gate_rejects_on_slice_degradation_and_sla() -> None:
    df = _make_df()
    rng = np.random.default_rng(42)
    y_true = df["duration_min"].to_numpy().astype(np.float32)
    pred_champ = y_true + rng.normal(0.0, 3.0, size=len(y_true)).astype(np.float32)
    pred_chall = y_true + rng.normal(0.0, 2.0, size=len(y_true)).astype(np.float32)

    # Deliberately break night slice predictions!
    hours = df["tpep_pickup_datetime"].dt.hour().to_numpy()
    night_mask = (hours >= 0) & (hours < 6)
    pred_chall[night_mask] += 12.0

    dec = evaluate_promotion_gate(
        y_true=y_true,
        pred_champ=pred_champ,
        pred_chall=pred_chall,
        df_oot=df,
        challenger_conformal_coverage=0.90,
        challenger_p95_ms=25.0,  # Also violates SLA=15ms
        policy=GatePolicy(n_bootstrap=100, max_p95_latency_ms=15.0),
    )
    assert dec.approved is False
    assert dec.checks["slice_guardrail"] is False
    assert dec.checks["latency_sla"] is False


def test_online_feature_store_upsert_is_idempotent(tmp_path: Path) -> None:
    df = _make_df()
    pit = build_pit_dataframe(df, global_prior_eta=12.0)
    pq_path = export_online_zone_features(pit, tmp_path / "zones.parquet")
    db_url = f"sqlite:///{(tmp_path / 'online.db').as_posix()}"

    n1 = materialize_online_features(pq_path, db_url=db_url)
    n2 = materialize_online_features(pq_path, db_url=db_url)
    assert n1 == n2 and n1 > 100

    eng = create_engine(db_url)
    with eng.connect() as conn:
        cnt = conn.execute(text("SELECT COUNT(*) FROM zone_online_features")).scalar()
    eng.dispose()
    assert cnt == n1
