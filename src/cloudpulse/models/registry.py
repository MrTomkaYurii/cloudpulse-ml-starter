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
    uri = resolve_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    preds = np.asarray(model.predict(x_sample[:10]), dtype=np.float32)
    signature = infer_signature(x_sample[:10], preds)

    conf_path = save_conformal_artifact(conformal, artifacts_dir / f"conformal_{alias}.json")

    with mlflow.start_run(run_name=f"register_{alias}") as run:
        mlflow.set_tags({"git_sha": _current_git_sha(), "target_alias": alias})
        mlflow.log_params({k: v for k, v in params.items() if k not in {"verbose", "n_jobs"}})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(conf_path), artifact_path="conformal")

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=x_sample[:3],
            registered_model_name=model_name,
            skops_trusted_types=[
                "collections.OrderedDict",
                "lightgbm.basic.Booster",
                "lightgbm.sklearn.LGBMRegressor",
            ],
        )
        run_id = run.info.run_id
        version = str(model_info.registered_model_version)

    client = MlflowClient(tracking_uri=uri)
    client.set_registered_model_alias(name=model_name, alias=alias, version=version)
    logger.info("Registered {} v{} with alias @{} (run={})", model_name, version, alias, run_id)

    return RegisteredVersionInfo(
        model_name=model_name,
        version=version,
        alias=alias,
        run_id=run_id,
    )
