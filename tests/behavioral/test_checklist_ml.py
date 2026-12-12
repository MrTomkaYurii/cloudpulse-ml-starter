"""Behavioral ML Testing Pyramid (CheckList: MFT, Invariance, Directional Expectation & SLA)."""

from __future__ import annotations

import time
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pytest

from cloudpulse.data.loader import generate_synthetic_trips
from cloudpulse.features.pit_pipeline import build_pit_dataframe, extract_pit_matrices
from cloudpulse.models.onnx_export import export_lightgbm_to_onnx
from cloudpulse.serving.feature_store import OnlineFeatureStoreClient
from cloudpulse.serving.predictor import ONNXETAPredictor
from cloudpulse.serving.schemas import PredictRequest


@pytest.fixture(scope="module")
def behavioral_predictor(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[ONNXETAPredictor, OnlineFeatureStoreClient]:
    tmp = tmp_path_factory.mktemp("behavioral")
    raw = generate_synthetic_trips(n_rows=1_500, seed=42, month="2024-01")
    df = raw.with_columns(
        ((raw["tpep_dropoff_datetime"] - raw["tpep_pickup_datetime"]).dt.total_seconds() / 60.0).alias(
            "duration_min"
        )
    )
    x_mat, y_vec, _ = extract_pit_matrices(build_pit_dataframe(df, global_prior_eta=12.0))
    model = lgb.LGBMRegressor(n_estimators=80, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    model.fit(x_mat, y_vec)
    onnx_path = export_lightgbm_to_onnx(model, x_mat.shape[1], tmp / "behav.onnx")
    fs = OnlineFeatureStoreClient(db_url=f"sqlite:///{(tmp / 'fs.db').as_posix()}")
    pred = ONNXETAPredictor(onnx_path=onnx_path, conformal_quantile=5.0)
    return pred, fs


def test_mft_minimum_functionality_sanity(
    behavioral_predictor: tuple[ONNXETAPredictor, OnlineFeatureStoreClient],
) -> None:
    """MFT: Typical short/medium/long trips produce physically plausible ETAs and valid intervals."""
    pred, fs = behavioral_predictor
    for dist, low_exp, high_exp in [(1.0, 2.0, 25.0), (5.0, 8.0, 45.0), (15.0, 25.0, 95.0)]:
        req = PredictRequest(
            pickup_zone=161,
            dropoff_zone=236,
            trip_distance=dist,
            pickup_datetime=datetime(2024, 3, 15, 14, 0),
        )
        eta, low, high, _, _, _ = pred.predict_one(req, fs)
        assert low_exp <= eta <= high_exp, f"Implausible ETA={eta} for dist={dist}"
        assert low < eta < high


def test_invariance_client_id_does_not_alter_prediction(
    behavioral_predictor: tuple[ONNXETAPredictor, OnlineFeatureStoreClient],
) -> None:
    """INV: Changing irrelevant metadata (client_id) MUST NOT change the predicted ETA."""
    pred, fs = behavioral_predictor
    r1 = PredictRequest(
        pickup_zone=132,
        dropoff_zone=161,
        trip_distance=10.0,
        pickup_datetime=datetime(2024, 3, 15, 18, 0),
        client_id="alice",
    )
    r2 = PredictRequest(
        pickup_zone=132,
        dropoff_zone=161,
        trip_distance=10.0,
        pickup_datetime=datetime(2024, 3, 15, 18, 0),
        client_id="bob_999",
    )
    y1, *_ = pred.predict_one(r1, fs)
    y2, *_ = pred.predict_one(r2, fs)
    assert abs(y1 - y2) < 1e-6


def test_directional_expectation_longer_distance_increases_eta(
    behavioral_predictor: tuple[ONNXETAPredictor, OnlineFeatureStoreClient],
) -> None:
    """DIR: Increasing trip_distance from 2 mi to 10 mi MUST increase ETA in >=95% of cases."""
    pred, fs = behavioral_predictor
    rng = np.random.default_rng(42)
    passed = 0
    total = 50
    for _ in range(total):
        pu = int(rng.integers(1, 260))
        do = int(rng.integers(1, 260))
        hr = int(rng.integers(0, 24))
        dt = datetime(2024, 3, 15, hr, 15)
        y_short, *_ = pred.predict_one(
            PredictRequest(pickup_zone=pu, dropoff_zone=do, trip_distance=2.0, pickup_datetime=dt), fs
        )
        y_long, *_ = pred.predict_one(
            PredictRequest(pickup_zone=pu, dropoff_zone=do, trip_distance=10.0, pickup_datetime=dt), fs
        )
        if y_long > y_short:
            passed += 1
    pass_rate = passed / total
    assert pass_rate >= 0.95, f"Directional expectation failed: pass_rate={pass_rate:.2%}"


def test_onnx_inference_latency_sla_gate(
    behavioral_predictor: tuple[ONNXETAPredictor, OnlineFeatureStoreClient],
) -> None:
    """SLA Gate: Single-request ONNX p95 latency MUST stay strictly below 10.0 ms."""
    pred, fs = behavioral_predictor
    req = PredictRequest(
        pickup_zone=161,
        dropoff_zone=236,
        trip_distance=4.2,
        pickup_datetime=datetime(2024, 3, 15, 10, 0),
    )
    lats: list[float] = []
    for _ in range(100):
        t0 = time.perf_counter()
        pred.predict_one(req, fs)
        lats.append((time.perf_counter() - t0) * 1000.0)
    p95 = float(np.percentile(lats, 95))
    assert p95 < 10.0, f"Latency SLA violated: p95={p95:.3f} ms"
