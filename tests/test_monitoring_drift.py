"""Tests for Prometheus /metrics, Drift Monitor (PSI/KS/Wasserstein/Domain Clf), and Cooldown (v0.8)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from cloudpulse.data.loader import generate_synthetic_trips
from cloudpulse.evaluation.report_v08 import generate_v08_report
from cloudpulse.monitoring.drift import compute_psi, run_drift_analysis, save_drift_json
from cloudpulse.monitoring.retrain_trigger import evaluate_retrain_trigger
from cloudpulse.serving.metrics import observe_prediction, render_prometheus_metrics


def test_prometheus_metrics_exposition() -> None:
    observe_prediction("/predict", "champion", 4.2, 14.5, 11.0)
    payload, ctype = render_prometheus_metrics()
    assert b"cloudpulse_requests_total" in payload
    assert b"cloudpulse_predicted_eta_minutes" in payload
    assert "text/plain" in ctype


def test_psi_and_drift_detection_and_cooldown(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(10.0, 2.0, size=2_000)
    same = rng.normal(10.0, 2.0, size=2_000)
    shifted = rng.normal(14.5, 3.0, size=2_000)
    assert compute_psi(ref, same) < 0.05
    assert compute_psi(ref, shifted) > 0.25

    df_ref = generate_synthetic_trips(n_rows=1_000, seed=42, month="2024-01").with_columns(
        pl.lit(12.0).alias("duration_min")
    )
    # Create strongly shifted current window
    df_cur = generate_synthetic_trips(n_rows=1_000, seed=99, month="2024-06").with_columns(
        (pl.col("trip_distance") * 1.8 + 2.0).alias("trip_distance"),
        pl.lit(24.0).alias("duration_min"),
    )

    rep = run_drift_analysis(
        df_ref,
        df_cur,
        columns=["trip_distance", "duration_min", "passenger_count"],
        reference_label="2024-01",
        current_label="2024-06",
        figures_dir=tmp_path / "figs",
    )
    assert rep.overall_drift_detected is True
    assert rep.domain_classifier_auc > 0.70
    assert (tmp_path / "figs" / "v08_drift_diagnostics.png").exists()

    json_p = save_drift_json(rep, tmp_path / "drift.json")
    assert json_p.exists()

    state_file = tmp_path / "retrain_state.json"
    d1 = evaluate_retrain_trigger(rep, state_file=state_file, cooldown_hours=24.0, dry_run=True)
    d2 = evaluate_retrain_trigger(rep, state_file=state_file, cooldown_hours=24.0, dry_run=True)
    assert d1.should_retrain is True
    assert d2.should_retrain is False
    assert d2.cooldown_blocked is True

    md = generate_v08_report(rep, d1, d2, tmp_path / "v08.md")
    assert "Domain Classifier" in md.read_text(encoding="utf-8")
