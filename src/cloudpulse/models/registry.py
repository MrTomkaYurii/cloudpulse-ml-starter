"""MLflow Model Registry management with Model Signature, Conformal artifact, and Aliases (v0.3)."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from loguru import logger
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from cloudpulse.evaluation.conformal import ConformalCalibration, save_conformal_artifact

DEFAULT_MODEL_NAME = "cloudpulse-eta"


@dataclass(frozen=True)
class RegisteredVersionInfo:
    """Metadata for a registered MLflow Model Version."""

    model_name: str
    version: str
    alias: str
    run_id: str


def resolve_tracking_uri(explicit_uri: str | None = None) -> str:
    """Resolve MLflow Tracking URI from explicit arg, env var (DagsHub), or local SQLite fallback."""
    if explicit_uri:
        return explicit_uri
    env_uri = os.getenv("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    return "sqlite:///mlflow.db"


def _current_git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        return out
    except Exception:  # noqa: BLE001
        return "unknown"


def register_model_with_alias(
    model: Any,
    x_sample: np.ndarray,
    metrics: dict[str, float],
    params: dict[str, Any],
    conformal: ConformalCalibration,
    alias: str,
    model_name: str = DEFAULT_MODEL_NAME,
    experiment_name: str = "cloudpulse-v03-registry",
    tracking_uri: str | None = None,
    artifacts_dir: Path = Path("artifacts"),
) -> RegisteredVersionInfo:
    """Log model with signature + conformal JSON to MLflow Registry and assign alias."""
    # TODO 3 (Lab03): Зареєструйте модель у MLflow 3 (skops) та призначте alias.
    raise NotImplementedError("TODO 3 (Lab03): Зареєструйте модель у MLflow 3 (skops) та призначте alias.")
