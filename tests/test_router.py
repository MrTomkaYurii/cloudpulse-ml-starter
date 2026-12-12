"""Tests for Shadow/Canary Sticky Router, Shadow Fault Isolation, SRM chi-square, and Web UI (v0.6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
from fastapi.testclient import TestClient

from cloudpulse.data.loader import generate_synthetic_trips
from cloudpulse.features.pit_pipeline import build_pit_dataframe, extract_pit_matrices
from cloudpulse.models.onnx_export import export_lightgbm_to_onnx
from cloudpulse.serving.ab_analytics import compute_srm_check
from cloudpulse.serving.app import create_app
from cloudpulse.serving.router import sticky_bucket


def _export_two_models(tmp_path: Path) -> tuple[Path, Path]:
    raw = generate_synthetic_trips(n_rows=500, seed=42, month="2024-01")
    df = raw.with_columns(
        ((raw["tpep_dropoff_datetime"] - raw["tpep_pickup_datetime"]).dt.total_seconds() / 60.0).alias(
            "duration_min"
        )
    )
    x_mat, y_vec, _ = extract_pit_matrices(build_pit_dataframe(df, global_prior_eta=12.0))
    m1 = lgb.LGBMRegressor(n_estimators=20, random_state=42, verbose=-1).fit(x_mat, y_vec)
    m2 = lgb.LGBMRegressor(n_estimators=40, random_state=43, verbose=-1).fit(x_mat, y_vec)
    p1 = export_lightgbm_to_onnx(m1, x_mat.shape[1], tmp_path / "champ.onnx")
    p2 = export_lightgbm_to_onnx(m2, x_mat.shape[1], tmp_path / "chall.onnx")
    return p1, p2


def test_sticky_bucket_is_deterministic_and_uniform() -> None:
    assert sticky_bucket("user_42") == sticky_bucket("user_42")
    buckets = [sticky_bucket(f"u_{i}") for i in range(1_000)]
    share = sum(b < 0.20 for b in buckets) / len(buckets)
    assert 0.16 <= share <= 0.24


def test_srm_chi_square_detects_skewed_split() -> None:
    ok = compute_srm_check(n_champion=805, n_challenger=195, expected_challenger_ratio=0.20)
    assert ok["srm_checked"] is True
    assert ok["srm_detected"] is False

    skewed = compute_srm_check(n_champion=920, n_challenger=80, expected_challenger_ratio=0.20)
    assert skewed["srm_detected"] is True


def test_shadow_and_canary_modes_end_to_end(tmp_path: Path) -> None:
    p1, p2 = _export_two_models(tmp_path)
    db_url = f"sqlite:///{(tmp_path / 'ab.db').as_posix()}"

    # 1. Shadow mode: user always gets champion, challenger runs in background
    app_shadow = create_app(champion_onnx=p1, challenger_onnx=p2, db_url=db_url, routing_mode="shadow")
    with TestClient(app_shadow) as client:
        assert client.get("/").status_code == 200
        for i in range(10):
            r = client.post(
                "/predict",
                json={
                    "pickup_zone": 132,
                    "dropoff_zone": 161,
                    "trip_distance": 8.0,
                    "pickup_datetime": "2024-03-15T18:00:00",
                    "client_id": f"shadow_u_{i}",
                },
            )
            assert r.status_code == 200
            assert r.json()["model_alias"] == "champion"

        ab: dict[str, Any] = client.get("/ab-report").json()
        assert ab["champion"]["count"] == 10
        assert ab["challenger_shadow"]["count"] == 10
        assert ab["shadow_diff"]["paired_count"] == 10
        assert ab["srm"]["srm_checked"] is False
        assert ab["srm"]["srm_detected"] is False
        assert ab["srm"]["reason"] == "shadow_mode_only"

    # 2. Canary mode: ~20% sticky traffic routed to challenger
    db_canary = f"sqlite:///{(tmp_path / 'canary.db').as_posix()}"
    app_canary = create_app(
        champion_onnx=p1,
        challenger_onnx=p2,
        db_url=db_canary,
        routing_mode="canary",
        canary_ratio=0.25,
    )
    with TestClient(app_canary) as client:
        aliases = set()
        for i in range(40):
            r = client.post(
                "/predict",
                json={
                    "pickup_zone": 161,
                    "dropoff_zone": 236,
                    "trip_distance": 3.2,
                    "pickup_datetime": "2024-03-15T10:00:00",
                    "client_id": f"canary_u_{i}",
                },
            )
            aliases.add(r.json()["model_alias"])
        assert aliases == {"champion", "challenger"}
