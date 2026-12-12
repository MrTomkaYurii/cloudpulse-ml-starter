"""Unit tests for leakage prevention, feature extraction, and training determinism."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cloudpulse.config import AppConfig, DataConfig, ModelConfig
from cloudpulse.data.loader import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    generate_synthetic_trips,
    load_and_clean_trips,
)
from cloudpulse.features.basic import BASIC_FEATURE_COLUMNS, build_basic_features
from cloudpulse.models.baseline import compute_slice_metrics, save_artifacts, train_and_evaluate


def test_no_target_leakage_in_feature_list() -> None:
    leaked = set(BASIC_FEATURE_COLUMNS).intersection(FORBIDDEN_LEAKAGE_COLUMNS)
    assert not leaked, f"Target leakage columns found in features: {leaked}"


def test_feature_extraction_shapes_and_ranges(tmp_path: Path) -> None:
    raw_df = generate_synthetic_trips(n_rows=1_500, seed=42, month="2024-01")
    pq_path = tmp_path / "yellow_tripdata_2024-01.parquet"
    raw_df.write_parquet(pq_path)

    cfg = DataConfig(train_month="2024-01", val_month="2024-02", sample_size=1_500)
    clean_df = load_and_clean_trips(pq_path, cfg, seed=42)
    x_mat, y_vec, names = build_basic_features(clean_df)

    assert x_mat.shape == (clean_df.height, len(BASIC_FEATURE_COLUMNS))
    assert y_vec.shape == (clean_df.height,)
    assert names == BASIC_FEATURE_COLUMNS
    assert not np.isnan(x_mat).any()
    assert float(y_vec.min()) >= cfg.min_duration_min
    assert float(y_vec.max()) <= cfg.max_duration_min


def test_training_is_100_percent_deterministic(tmp_path: Path) -> None:
    df_train_raw = generate_synthetic_trips(n_rows=2_000, seed=42, month="2024-01")
    df_val_raw = generate_synthetic_trips(n_rows=1_000, seed=43, month="2024-02")

    p_train = tmp_path / "train.parquet"
    p_val = tmp_path / "val.parquet"
    df_train_raw.write_parquet(p_train)
    df_val_raw.write_parquet(p_val)

    cfg = AppConfig(
        seed=42,
        data=DataConfig(
            train_month="2024-01",
            val_month="2024-02",
            sample_size=2_000,
            artifacts_dir=tmp_path / "artifacts",
        ),
        model=ModelConfig(type="lightgbm", params={"n_estimators": 50, "learning_rate": 0.1}),
    )

    df_val_clean = load_and_clean_trips(p_val, cfg.data, seed=42)
    x_tr, y_tr, feat_names = build_basic_features(load_and_clean_trips(p_train, cfg.data, seed=42))
    x_va, y_va, _ = build_basic_features(df_val_clean)

    model1, m1, y_pred1 = train_and_evaluate(x_tr, y_tr, x_va, y_va, cfg)
    _, m2, _ = train_and_evaluate(x_tr, y_tr, x_va, y_va, cfg)

    assert abs(m1.rmse - m2.rmse) < 1e-6
    assert abs(m1.mae - m2.mae) < 1e-6
    assert m1.rmse < 5.0  # Synthetic signal should be learned easily

    slices = compute_slice_metrics(df_val_clean, y_va, y_pred1)
    assert "rush_hour" in slices
    assert "weekend" in slices

    model_path, metrics_path = save_artifacts(
        model1, m1, feat_names, cfg.data.artifacts_dir, slice_metrics=slices
    )
    assert model_path.exists()
    assert metrics_path.exists()
