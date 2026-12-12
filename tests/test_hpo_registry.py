"""Tests for Multi-Objective Optuna HPO and MLflow Model Registry Aliases (v0.3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from mlflow.tracking import MlflowClient

from cloudpulse.data.loader import generate_synthetic_trips
from cloudpulse.evaluation.conformal import evaluate_conformal
from cloudpulse.evaluation.report_v03 import generate_v03_report
from cloudpulse.evaluation.time_split import build_temporal_splits
from cloudpulse.models.hpo import run_multi_objective_hpo
from cloudpulse.models.registry import register_model_with_alias


def _with_dur(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        ((pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds() / 60.0).alias(
            "duration_min"
        )
    )


def test_hpo_and_mlflow_registry_end_to_end(tmp_path: Path) -> None:
    df1 = _with_dur(generate_synthetic_trips(n_rows=600, seed=1, month="2024-01"))
    df2 = _with_dur(generate_synthetic_trips(n_rows=600, seed=2, month="2024-02"))
    df3 = _with_dur(generate_synthetic_trips(n_rows=400, seed=3, month="2024-03"))

    splits = build_temporal_splits(df1, df2, df3)
    db_uri = f"sqlite:///{(tmp_path / 'mlflow_test.db').as_posix()}"
    figs = tmp_path / "figures"

    hpo = run_multi_objective_hpo(
        splits=splits,
        n_trials=4,
        sla_ms=50.0,
        seed=42,
        experiment_name="test-hpo",
        tracking_uri=db_uri,
        figures_dir=figs,
    )
    assert len(hpo.all_trials) == 4
    assert len(hpo.pareto_trials) >= 1
    assert (figs / "v03_pareto_front.png").exists()

    p_cal = np.asarray(hpo.champion_model.predict(splits.x_cal), dtype=np.float32)
    p_oot = np.asarray(hpo.champion_model.predict(splits.x_oot), dtype=np.float32)
    c90 = evaluate_conformal(splits.y_cal, p_cal, splits.y_oot, p_oot, df_test=splits.oot_df, alpha=0.10)

    champ_reg = register_model_with_alias(
        model=hpo.champion_model,
        x_sample=splits.x_val,
        metrics={"val_rmse": hpo.champion.val_rmse},
        params=hpo.champion.params,
        conformal=c90,
        alias="champion",
        model_name="cloudpulse-eta-test",
        tracking_uri=db_uri,
        artifacts_dir=tmp_path / "artifacts",
    )
    chall_reg = register_model_with_alias(
        model=hpo.challenger_model,
        x_sample=splits.x_val,
        metrics={"val_rmse": hpo.challenger.val_rmse},
        params=hpo.challenger.params,
        conformal=c90,
        alias="challenger",
        model_name="cloudpulse-eta-test",
        tracking_uri=db_uri,
        artifacts_dir=tmp_path / "artifacts",
    )

    client = MlflowClient(tracking_uri=db_uri)
    mv_champ = client.get_model_version_by_alias("cloudpulse-eta-test", "champion")
    mv_chall = client.get_model_version_by_alias("cloudpulse-eta-test", "challenger")
    assert str(mv_champ.version) == champ_reg.version
    assert str(mv_chall.version) == chall_reg.version

    rep = generate_v03_report(
        hpo, [c90], 3.1, 3.2, champ_reg, chall_reg, sla_ms=50.0, out_path=tmp_path / "v03.md"
    )
    assert "Pareto" in rep.read_text(encoding="utf-8")
