"""Deterministic baseline model training, slice evaluation, and artifact persistence (v0.1)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
from loguru import logger
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cloudpulse.config import AppConfig


@dataclass(frozen=True)
class EvaluationMetrics:
    """Standardized regression metrics for ETA prediction."""

    rmse: float
    mae: float
    mape_pct: float
    p95_abs_error: float
    train_seconds: float
    n_train: int
    n_val: int


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_seconds: float,
    n_train: int,
) -> EvaluationMetrics:
    """Compute regression metrics including tail error (p95)."""
    abs_err = np.abs(y_true - y_pred)
    mape = float(np.mean(abs_err / np.maximum(y_true, 1.0)) * 100.0)
    return EvaluationMetrics(
        rmse=float(root_mean_squared_error(y_true, y_pred)),
        mae=float(mean_absolute_error(y_true, y_pred)),
        mape_pct=mape,
        p95_abs_error=float(np.percentile(abs_err, 95)),
        train_seconds=round(train_seconds, 3),
        n_train=n_train,
        n_val=int(len(y_true)),
    )


def compute_slice_metrics(
    df_val: pl.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Evaluate RMSE and MAE across operational time slices (night, rush_hour, midday, weekend)."""
    hours = df_val["tpep_pickup_datetime"].dt.hour().to_numpy()
    weekdays = df_val["tpep_pickup_datetime"].dt.weekday().to_numpy()

    masks: dict[str, np.ndarray] = {
        "night_00_06": (hours >= 0) & (hours < 6),
        "rush_hour": ((hours >= 8) & (hours <= 10)) | ((hours >= 17) & (hours <= 19)),
        "midday_11_16": (hours >= 11) & (hours <= 16),
        "weekend": weekdays >= 6,
    }
    report: dict[str, dict[str, float]] = {}
    for name, mask in masks.items():
        count = int(mask.sum())
        if count < 10:
            continue
        report[name] = {
            "count": float(count),
            "rmse": float(root_mean_squared_error(y_true[mask], y_pred[mask])),
            "mae": float(mean_absolute_error(y_true[mask], y_pred[mask])),
        }
    return report


def build_estimator(cfg: AppConfig) -> Any:
    """Instantiate a deterministic scikit-learn compatible estimator."""
    params = dict(cfg.model.params)
    if cfg.model.type == "lightgbm":
        params.setdefault("random_state", cfg.seed)
        params.setdefault("deterministic", True)
        params.setdefault("force_col_wise", True)
        params.setdefault("verbose", -1)
        return lgb.LGBMRegressor(**params)
    if cfg.model.type == "ridge":
        alpha = float(params.get("alpha", 1.0))
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha, random_state=cfg.seed)),
            ]
        )
    raise ValueError(f"Unsupported model type: {cfg.model.type}")


def train_and_evaluate(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cfg: AppConfig,
) -> tuple[Any, EvaluationMetrics, np.ndarray]:
    """Train estimator deterministically and evaluate on out-of-time validation data."""
    model = build_estimator(cfg)
    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    elapsed = time.perf_counter() - t0

    y_pred = np.asarray(model.predict(x_val), dtype=np.float32)
    metrics = compute_metrics(
        y_true=y_val,
        y_pred=y_pred,
        train_seconds=elapsed,
        n_train=int(len(y_train)),
    )
    logger.info(
        "Trained {} in {:.2f}s | Val RMSE={:.4f} min | MAE={:.4f} min | P95 Err={:.2f} min",
        cfg.model.type,
        metrics.train_seconds,
        metrics.rmse,
        metrics.mae,
        metrics.p95_abs_error,
    )
    return model, metrics, y_pred


def save_artifacts(
    model: Any,
    metrics: EvaluationMetrics,
    feature_names: list[str],
    artifacts_dir: Path,
    model_tag: str = "baseline",
    slice_metrics: dict[str, dict[str, float]] | None = None,
) -> tuple[Path, Path]:
    """Persist trained model bundle and metrics JSON report."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / f"{model_tag}_model.joblib"
    metrics_path = artifacts_dir / f"{model_tag}_metrics.json"

    joblib.dump({"model": model, "feature_names": feature_names}, model_path)
    payload: dict[str, Any] = {"global": asdict(metrics), "slices": slice_metrics or {}}
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    logger.info("Saved model -> {} and metrics -> {}", model_path, metrics_path)
    return model_path, metrics_path
