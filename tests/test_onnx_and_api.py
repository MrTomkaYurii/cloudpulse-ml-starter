"""Tests for ONNX parity/benchmark, Online Feature Store lookup, and FastAPI endpoints (v0.5)."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
from fastapi.testclient import TestClient

from cloudpulse.data.loader import generate_synthetic_trips
from cloudpulse.evaluation.conformal import ConformalCalibration, save_conformal_artifact
from cloudpulse.evaluation.report_v05 import generate_v05_report
from cloudpulse.features.pit_pipeline import (
    build_pit_dataframe,
    export_online_zone_features,
    extract_pit_matrices,
)
from cloudpulse.models.onnx_export import benchmark_onnx_vs_native, export_lightgbm_to_onnx
from cloudpulse.pipelines.ct_pipeline import materialize_online_features
from cloudpulse.serving.app import create_app
from cloudpulse.serving.db import PredictionLogStore


def test_onnx_parity_and_fastapi_online_serving(tmp_path: Path) -> None:
    df = generate_synthetic_trips(n_rows=800, seed=42, month="2024-01").with_columns(
        (
            (
                generate_synthetic_trips(n_rows=800, seed=42, month="2024-01")["tpep_dropoff_datetime"]
                - generate_synthetic_trips(n_rows=800, seed=42, month="2024-01")["tpep_pickup_datetime"]
            ).dt.total_seconds()
            / 60.0
        ).alias("duration_min")
    )
    pit = build_pit_dataframe(df, global_prior_eta=12.0)
    x_mat, y_vec, _ = extract_pit_matrices(pit)

    model = lgb.LGBMRegressor(n_estimators=40, num_leaves=15, random_state=42, verbose=-1)
    model.fit(x_mat, y_vec)

    onnx_path = export_lightgbm_to_onnx(model, n_features=x_mat.shape[1], out_path=tmp_path / "m.onnx")
    bench = benchmark_onnx_vs_native(
        model, onnx_path, x_mat[:256], n_single=30, n_batch=5, figures_dir=tmp_path / "figs"
    )
    assert bench.max_abs_diff < 1e-2
    assert (tmp_path / "figs" / "v05_onnx_benchmark.png").exists()

    rep = generate_v05_report(bench, tmp_path / "v05.md")
    assert "ONNX Runtime" in rep.read_text(encoding="utf-8")

    # Materialize Online Feature Store into temp SQLite
    db_url = f"sqlite:///{(tmp_path / 'serving.db').as_posix()}"
    pq_online = export_online_zone_features(pit, tmp_path / "zones.parquet")
    materialize_online_features(pq_online, db_url=db_url)

    conf_path = save_conformal_artifact(
        ConformalCalibration(0.1, 0.9, 5.5, 0.90, 11.0, 400, 400, {}),
        tmp_path / "conformal.json",
    )

    app = create_app(
        champion_onnx=onnx_path, conformal_json=conf_path, db_url=db_url, routing_mode="single"
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        assert client.get("/model-info").json()["n_features"] == 15

        payload = {
            "pickup_zone": 132,
            "dropoff_zone": 161,
            "trip_distance": 12.5,
            "pickup_datetime": "2024-03-15T18:00:00",
            "passenger_count": 1.0,
            "client_id": "tester_1",
        }
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert body["interval_low"] < body["eta_minutes"] < body["interval_high"]

        # Invalid payload -> 422
        bad = dict(payload, trip_distance=-10.0)
        assert client.post("/predict", json=bad).status_code == 422

        # Batch endpoint
        rb = client.post("/predict_batch", json={"trips": [payload, payload]})
        assert rb.status_code == 200
        assert rb.json()["count"] == 2

    # Verify background task persisted prediction log
    logs = PredictionLogStore(db_url=db_url).fetch_recent(limit=10)
    assert len(logs) == 1
    assert logs[0]["client_id"] == "tester_1"
    assert np.isfinite(logs[0]["y_pred"])
