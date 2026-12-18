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
    # TODO (Lab07): інваріантність (INV)
    raise NotImplementedError("TODO (Lab07): інваріантність (INV)")


def test_directional_expectation_longer_distance_increases_eta(
    behavioral_predictor: tuple[ONNXETAPredictor, OnlineFeatureStoreClient],
) -> None:
    """DIR: Increasing trip_distance from 2 mi to 10 mi MUST increase ETA in >=95% of cases."""
    # TODO (Lab07): напрямок (DIR)
    raise NotImplementedError("TODO (Lab07): напрямок (DIR)")


def test_onnx_inference_latency_sla_gate(
    behavioral_predictor: tuple[ONNXETAPredictor, OnlineFeatureStoreClient],
) -> None:
    """SLA Gate: Single-request ONNX p95 latency MUST stay strictly below 10.0 ms."""
    # TODO (Lab07): межа затримки (SLA)
    raise NotImplementedError("TODO (Lab07): межа затримки (SLA)")
