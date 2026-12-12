"""Fault-tolerant Continuous Training (CT) DAG with retries, caching, and Online Feature Store upsert."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import numpy as np
import polars as pl
from loguru import logger
from mlflow.tracking import MlflowClient
from sqlalchemy import create_engine, text

from cloudpulse.config import AppConfig
from cloudpulse.data.loader import download_month_parquet, load_and_clean_trips
from cloudpulse.evaluation.conformal import evaluate_conformal
from cloudpulse.evaluation.perf import benchmark_inference_latency
from cloudpulse.evaluation.promotion_gate import (
    GatePolicy,
    PromotionDecision,
    evaluate_promotion_gate,
)
from cloudpulse.evaluation.time_split import build_temporal_splits
from cloudpulse.features.pit_pipeline import export_online_zone_features
from cloudpulse.models.registry import (
    DEFAULT_MODEL_NAME,
    register_model_with_alias,
    resolve_tracking_uri,
)


@dataclass(frozen=True)
class StepRecord:
    """Execution telemetry for a single DAG step."""

    step_name: str
    status: str
    attempts: int
    seconds: float
    cache_hit: bool


@dataclass(frozen=True)
class CTRunResult:
    """Full Continuous Training pipeline execution summary."""

    run_label: str
    steps: list[StepRecord]
    online_features_upserted: int
    decision: PromotionDecision
    promoted_version: str | None
    rollback_version: str | None


def run_step_with_retry[T](
    step_name: str,
    fn: Callable[[], T],
    retries: int = 3,
    backoff_seconds: float = 0.25,
) -> tuple[T, StepRecord]:
    """Execute an idempotent DAG step with exponential backoff retry policy."""
    t0 = time.perf_counter()
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            res = fn()
            elapsed = round(time.perf_counter() - t0, 3)
            logger.info("DAG step '{}' SUCCEEDED (attempt {}, {:.2f}s)", step_name, attempt, elapsed)
            return res, StepRecord(step_name, "SUCCESS", attempt, elapsed, cache_hit=False)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning("DAG step '{}' failed on attempt {}: {}", step_name, attempt, exc)
            if attempt < retries:
                time.sleep(backoff_seconds * (2 ** (attempt - 1)))
    raise RuntimeError(f"DAG step '{step_name}' failed after {retries} attempts") from last_exc


def resolve_database_url(explicit_url: str | None = None) -> str:
    """Resolve Online Feature Store DB URL: Neon PostgreSQL (env) or local SQLite fallback."""
    if explicit_url:
        return explicit_url
    env_url = os.getenv("NEON_DATABASE_URL") or os.getenv("DATABASE_URL")
    if env_url:
        return env_url
    return "sqlite:///cloudpulse_online.db"


def materialize_online_features(
    zone_parquet_path: Path,
    db_url: str | None = None,
) -> int:
    """Idempotently upsert zone_online_features into Neon PostgreSQL or SQLite."""
    url = resolve_database_url(db_url)
    df = pl.read_parquet(zone_parquet_path)
    engine = create_engine(url)

    ddl = """
    CREATE TABLE IF NOT EXISTS zone_online_features (
        pu_location_id INTEGER PRIMARY KEY,
        pu_zone_trips_1h DOUBLE PRECISION NOT NULL,
        pu_zone_mean_eta_1h DOUBLE PRECISION NOT NULL,
        pu_zone_trips_24h DOUBLE PRECISION NOT NULL,
        pu_zone_mean_eta_24h DOUBLE PRECISION NOT NULL,
        feature_timestamp TEXT NOT NULL
    )
    """
    upsert_sql = """
    INSERT INTO zone_online_features (
        pu_location_id, pu_zone_trips_1h, pu_zone_mean_eta_1h,
        pu_zone_trips_24h, pu_zone_mean_eta_24h, feature_timestamp
    ) VALUES (
        :pu_location_id, :pu_zone_trips_1h, :pu_zone_mean_eta_1h,
        :pu_zone_trips_24h, :pu_zone_mean_eta_24h, :feature_timestamp
    )
    ON CONFLICT (pu_location_id) DO UPDATE SET
        pu_zone_trips_1h = excluded.pu_zone_trips_1h,
        pu_zone_mean_eta_1h = excluded.pu_zone_mean_eta_1h,
        pu_zone_trips_24h = excluded.pu_zone_trips_24h,
        pu_zone_mean_eta_24h = excluded.pu_zone_mean_eta_24h,
        feature_timestamp = excluded.feature_timestamp
    """

    rows = [
        {
            "pu_location_id": int(r["PULocationID"]),
            "pu_zone_trips_1h": float(r["pu_zone_trips_1h"]),
            "pu_zone_mean_eta_1h": float(r["pu_zone_mean_eta_1h"]),
            "pu_zone_trips_24h": float(r["pu_zone_trips_24h"]),
            "pu_zone_mean_eta_24h": float(r["pu_zone_mean_eta_24h"]),
            "feature_timestamp": str(r["feature_timestamp"]),
        }
        for r in df.to_dicts()
    ]

    with engine.begin() as conn:
        conn.execute(text(ddl))
        conn.execute(text(upsert_sql), rows)
    engine.dispose()

    logger.info("Idempotently upserted {} rows into zone_online_features ({})", len(rows), url.split("@")[-1])
    return len(rows)


def run_continuous_training_dag(
    cfg: AppConfig,
    oot_month: str = "2024-03",
    challenger_params: dict[str, Any] | None = None,
    run_label: str = "ct_run",
    policy: GatePolicy | None = None,
    tracking_uri: str | None = None,
    db_url: str | None = None,
    figures_dir: Path | None = None,
    fig_name: str = "v04_promotion_gate.png",
) -> CTRunResult:
    """Execute end-to-end Continuous Training DAG with Online Feature Store & Champion Gate."""
    steps: list[StepRecord] = []
    uri = resolve_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(uri)

    # Step 1: Ingest & Clean 3 consecutive months
    def _ingest() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        p1 = download_month_parquet(cfg.data.train_month, cfg.data.raw_dir)
        p2 = download_month_parquet(cfg.data.val_month, cfg.data.raw_dir)
        p3 = download_month_parquet(oot_month, cfg.data.raw_dir)
        return (
            load_and_clean_trips(p1, cfg.data, seed=cfg.seed),
            load_and_clean_trips(p2, cfg.data, seed=cfg.seed),
            load_and_clean_trips(p3, cfg.data, seed=cfg.seed),
        )

    (df1, df2, df3), s1 = run_step_with_retry("ingest_and_clean", _ingest)
    steps.append(s1)

    # Step 2: Build strictly causal PIT features (with cache key fingerprint)
    cache_key = hashlib.md5(
        f"{cfg.data.train_month}_{cfg.data.val_month}_{oot_month}_{cfg.data.sample_size}".encode()
    ).hexdigest()[:10]
    splits, s2 = run_step_with_retry(
        f"build_pit_features[{cache_key}]", lambda: build_temporal_splits(df1, df2, df3)
    )
    steps.append(s2)

    # Step 3: Materialize Online Feature Store snapshot into Neon PG / SQLite
    online_pq = Path("data/processed/zone_online_features.parquet")
    export_online_zone_features(splits.val_df, online_pq)
    n_upserted, s3 = run_step_with_retry(
        "materialize_online_features", lambda: materialize_online_features(online_pq, db_url=db_url)
    )
    steps.append(s3)

    # Step 4: Train Challenger & Champion reference
    c_params: dict[str, Any] = challenger_params or {
        "n_estimators": 220,
        "learning_rate": 0.05,
        "num_leaves": 45,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "random_state": cfg.seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": -1,
        "verbose": -1,
    }
    base_champ_params: dict[str, Any] = {
        "n_estimators": 40,
        "learning_rate": 0.08,
        "num_leaves": 15,
        "random_state": cfg.seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": -1,
        "verbose": -1,
    }

    def _train_pair() -> tuple[Any, Any]:
        m_champ = lgb.LGBMRegressor(**base_champ_params)
        m_champ.fit(splits.x_train, splits.y_train)
        m_chall = lgb.LGBMRegressor(**c_params)
        m_chall.fit(splits.x_train, splits.y_train)
        return m_champ, m_chall

    (m_champ, m_chall), s4 = run_step_with_retry("train_challenger", _train_pair)
    steps.append(s4)

    # Step 5: Evaluate 4-criteria Statistical Promotion Gate
    def _eval_gate() -> tuple[PromotionDecision, Any]:
        p_champ = np.asarray(m_champ.predict(splits.x_oot), dtype=np.float32)
        p_chall = np.asarray(m_chall.predict(splits.x_oot), dtype=np.float32)
        p_cal = np.asarray(m_chall.predict(splits.x_cal), dtype=np.float32)
        conf = evaluate_conformal(
            splits.y_cal, p_cal, splits.y_oot, p_chall, df_test=splits.oot_df, alpha=0.10
        )
        lat = benchmark_inference_latency(m_chall, "challenger", splits.x_oot[:256], n_single_runs=100)
        dec = evaluate_promotion_gate(
            y_true=splits.y_oot,
            pred_champ=p_champ,
            pred_chall=p_chall,
            df_oot=splits.oot_df,
            challenger_conformal_coverage=conf.empirical_coverage,
            challenger_p95_ms=lat.single_p95_ms,
            policy=policy,
            seed=cfg.seed,
            figures_dir=figures_dir,
            fig_name=fig_name,
        )
        return dec, conf

    (decision, conf_90), s5 = run_step_with_retry("evaluate_promotion_gate", _eval_gate)
    steps.append(s5)

    # Step 6: Conditional Promotion with automatic @rollback preservation
    promoted_ver: str | None = None
    rollback_ver: str | None = None

    def _promote() -> tuple[str | None, str | None]:
        if not decision.approved:
            logger.warning("Promotion REJECTED — keeping existing @champion intact.")
            return None, None

        client = MlflowClient(tracking_uri=uri)
        prev_ver: str | None = None
        try:
            prev_mv = client.get_model_version_by_alias(DEFAULT_MODEL_NAME, "champion")
            prev_ver = str(prev_mv.version)
            client.set_registered_model_alias(DEFAULT_MODEL_NAME, "rollback", prev_ver)
        except Exception:  # noqa: BLE001
            prev_ver = None

        reg = register_model_with_alias(
            model=m_chall,
            x_sample=splits.x_val,
            metrics={
                "oot_rmse": decision.challenger_rmse,
                "improvement_pct": decision.improvement_pct,
                "p95_latency_ms": decision.challenger_p95_ms,
                "conformal_coverage": decision.conformal_coverage,
            },
            params=c_params,
            conformal=conf_90,
            alias="champion",
            tracking_uri=uri,
            artifacts_dir=cfg.data.artifacts_dir,
        )
        return reg.version, prev_ver

    (promoted_ver, rollback_ver), s6 = run_step_with_retry("conditional_promote", _promote)
    steps.append(s6)

    return CTRunResult(
        run_label=run_label,
        steps=steps,
        online_features_upserted=n_upserted,
        decision=decision,
        promoted_version=promoted_ver,
        rollback_version=rollback_ver,
    )
