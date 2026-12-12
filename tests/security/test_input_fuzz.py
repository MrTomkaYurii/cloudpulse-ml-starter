"""Security & input fuzzing tests: API must NEVER return 500 on malformed or adversarial inputs."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import pytest
from fastapi.testclient import TestClient

from cloudpulse.data.loader import generate_synthetic_trips
from cloudpulse.features.pit_pipeline import build_pit_dataframe, extract_pit_matrices
from cloudpulse.models.onnx_export import export_lightgbm_to_onnx
from cloudpulse.serving.app import create_app


@pytest.mark.parametrize(
    "bad_payload",
    [
        {
            "pickup_zone": 9999,
            "dropoff_zone": 1,
            "trip_distance": 2.0,
            "pickup_datetime": "2024-03-15T10:00:00",
        },
        {
            "pickup_zone": 1,
            "dropoff_zone": -5,
            "trip_distance": 2.0,
            "pickup_datetime": "2024-03-15T10:00:00",
        },
        {"pickup_zone": 1, "dropoff_zone": 2, "trip_distance": 0.0, "pickup_datetime": "2024-03-15T10:00:00"},
        {
            "pickup_zone": 1,
            "dropoff_zone": 2,
            "trip_distance": 5000.0,
            "pickup_datetime": "2024-03-15T10:00:00",
        },
        {"pickup_zone": 1, "dropoff_zone": 2, "trip_distance": 2.0, "pickup_datetime": "not-a-date"},
        {
            "pickup_zone": 1,
            "dropoff_zone": 2,
            "trip_distance": 2.0,
            "pickup_datetime": "2024-03-15T10:00:00",
            "passenger_count": -1,
        },
    ],
)
def test_adversarial_and_malformed_inputs_never_500(tmp_path: Path, bad_payload: dict[str, object]) -> None:
    raw = generate_synthetic_trips(n_rows=300, seed=42, month="2024-01")
    df = raw.with_columns(
        ((raw["tpep_dropoff_datetime"] - raw["tpep_pickup_datetime"]).dt.total_seconds() / 60.0).alias(
            "duration_min"
        )
    )
    x_mat, y_vec, _ = extract_pit_matrices(build_pit_dataframe(df, global_prior_eta=12.0))
    m = lgb.LGBMRegressor(n_estimators=10, random_state=42, verbose=-1).fit(x_mat, y_vec)
    onnx_p = export_lightgbm_to_onnx(m, x_mat.shape[1], tmp_path / "fuzz.onnx")

    app = create_app(
        champion_onnx=onnx_p, db_url=f"sqlite:///{(tmp_path / 'f.db').as_posix()}", routing_mode="single"
    )
    with TestClient(app) as client:
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422
