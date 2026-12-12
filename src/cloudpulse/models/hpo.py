"""Multi-Objective Optuna HPO (Val RMSE vs Single P95 Latency) with MLflow nested runs (v0.3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
import mlflow
import numpy as np
import optuna
from loguru import logger
from sklearn.metrics import root_mean_squared_error

from cloudpulse.evaluation.perf import benchmark_inference_latency
from cloudpulse.evaluation.time_split import TemporalSplits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass(frozen=True)
class TrialSummary:
    """Recorded metrics and hyperparameters for one Multi-Objective Optuna trial."""

    trial_number: int
    val_rmse: float
    p95_latency_ms: float
    is_pareto: bool
    params: dict[str, Any]
    mlflow_run_id: str


@dataclass(frozen=True)
class MultiObjectiveHPOResult:
    """Complete Multi-Objective HPO outcome including selected champion and challenger."""

    all_trials: list[TrialSummary]
    pareto_trials: list[TrialSummary]
    champion: TrialSummary
    challenger: TrialSummary
    champion_model: Any
    challenger_model: Any
    parent_run_id: str


def run_multi_objective_hpo(
    splits: TemporalSplits,
    n_trials: int = 16,
    sla_ms: float = 12.0,
    seed: int = 42,
    experiment_name: str = "cloudpulse-v03-hpo",
    tracking_uri: str | None = None,
    figures_dir: Path | None = None,
) -> MultiObjectiveHPOResult:
    """Optimize (Val RMSE, Single P95 Latency) with NSGA-II and log nested runs to MLflow."""
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    trial_records: list[tuple[int, float, float, dict[str, Any], str]] = []

    with mlflow.start_run(run_name="multi_objective_hpo_parent") as parent_run:
        parent_id = parent_run.info.run_id
        mlflow.log_params({"n_trials": n_trials, "sla_ms": sla_ms, "seed": seed})

        def objective(trial: optuna.Trial) -> tuple[float, float]:
            params: dict[str, Any] = {
                "n_estimators": trial.suggest_int("n_estimators", 40, 260, step=20),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "max_depth": trial.suggest_int("max_depth", 4, 10),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 120),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                "random_state": seed,
                "deterministic": True,
                "force_col_wise": True,
                "n_jobs": -1,
                "verbose": -1,
            }
            model = lgb.LGBMRegressor(**params)
            model.fit(splits.x_train, splits.y_train)
            y_val_pred = np.asarray(model.predict(splits.x_val), dtype=np.float32)
            val_rmse = float(root_mean_squared_error(splits.y_val, y_val_pred))
            lat = benchmark_inference_latency(
                model, f"trial_{trial.number}", splits.x_val[:256], n_single_runs=80, n_batch_runs=5
            )
            p95_ms = lat.single_p95_ms

            with mlflow.start_run(run_name=f"trial_{trial.number:02d}", nested=True) as child:
                mlflow.log_params({k: v for k, v in params.items() if k not in {"verbose", "n_jobs"}})
                mlflow.log_metrics({"val_rmse": val_rmse, "p95_latency_ms": p95_ms})
                trial_records.append((trial.number, val_rmse, p95_ms, params, child.info.run_id))

            return val_rmse, p95_ms

        sampler = optuna.samplers.NSGAIISampler(seed=seed)
        study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)
        study.optimize(objective, n_trials=n_trials)

        pareto_nums = {t.number for t in study.best_trials}
        all_summaries = [
            TrialSummary(
                trial_number=num,
                val_rmse=round(rmse, 4),
                p95_latency_ms=round(lat, 3),
                is_pareto=(num in pareto_nums),
                params=params,
                mlflow_run_id=rid,
            )
            for num, rmse, lat, params, rid in trial_records
        ]
        pareto_list = sorted([s for s in all_summaries if s.is_pareto], key=lambda s: s.val_rmse)

        # Select champion: lowest Val RMSE strictly satisfying Latency SLA
        sla_compliant = sorted(
            [s for s in all_summaries if s.p95_latency_ms <= sla_ms], key=lambda s: s.val_rmse
        )
        ranked = sla_compliant if len(sla_compliant) >= 2 else sorted(all_summaries, key=lambda s: s.val_rmse)
        champion = ranked[0]
        challenger = ranked[1] if len(ranked) > 1 else ranked[0]

        # Refit final champion and challenger models on Train
        champ_model = lgb.LGBMRegressor(**champion.params)
        champ_model.fit(splits.x_train, splits.y_train)

        chall_model = lgb.LGBMRegressor(**challenger.params)
        chall_model.fit(splits.x_train, splits.y_train)

        mlflow.log_metrics(
            {
                "champion_val_rmse": champion.val_rmse,
                "champion_p95_ms": champion.p95_latency_ms,
                "n_pareto_trials": float(len(pareto_list)),
            }
        )

        if figures_dir is not None:
            pareto_img = figures_dir / "v03_pareto_front.png"
            _plot_pareto_front(all_summaries, champion, challenger, sla_ms, pareto_img)
            mlflow.log_artifact(str(pareto_img))

    logger.info(
        "Multi-Objective HPO finished ({} trials, {} Pareto) | Champion #{} RMSE={:.4f} p95={:.2f}ms",
        n_trials,
        len(pareto_list),
        champion.trial_number,
        champion.val_rmse,
        champion.p95_latency_ms,
    )
    return MultiObjectiveHPOResult(
        all_trials=all_summaries,
        pareto_trials=pareto_list,
        champion=champion,
        challenger=challenger,
        champion_model=champ_model,
        challenger_model=chall_model,
        parent_run_id=parent_id,
    )


def _plot_pareto_front(
    trials: list[TrialSummary],
    champion: TrialSummary,
    challenger: TrialSummary,
    sla_ms: float,
    out_path: Path,
) -> None:
    """Plot all HPO trials, Pareto-optimal frontier, SLA boundary, and @champion/@challenger."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=140)

    dom = [t for t in trials if not t.is_pareto]
    par = sorted([t for t in trials if t.is_pareto], key=lambda t: t.p95_latency_ms)

    if dom:
        ax.scatter(
            [t.p95_latency_ms for t in dom],
            [t.val_rmse for t in dom],
            color="#94a3b8",
            alpha=0.7,
            s=65,
            label="Dominated Trials",
        )
    ax.plot(
        [t.p95_latency_ms for t in par],
        [t.val_rmse for t in par],
        color="#ef4444",
        lw=2.0,
        marker="o",
        markersize=8,
        label="Pareto Frontier (NSGA-II)",
    )
    ax.scatter(
        [champion.p95_latency_ms],
        [champion.val_rmse],
        color="#16a34a",
        s=190,
        marker="*",
        zorder=6,
        edgecolor="black",
        label=(
            f"@champion (#{champion.trial_number}: {champion.val_rmse:.3f}m, {champion.p95_latency_ms:.2f}ms)"
        ),
    )
    ax.scatter(
        [challenger.p95_latency_ms],
        [challenger.val_rmse],
        color="#2563eb",
        s=110,
        marker="D",
        zorder=5,
        edgecolor="black",
        label=(
            f"@challenger (#{challenger.trial_number}: "
            f"{challenger.val_rmse:.3f}m, {challenger.p95_latency_ms:.2f}ms)"
        ),
    )
    ax.axvline(sla_ms, color="#dc2626", ls="--", lw=1.6, label=f"SLA Boundary ({sla_ms:.0f} ms)")

    ax.set_xlabel("Single-Request Inference Latency P95 (ms)  [Minimize]")
    ax.set_ylabel("Validation RMSE (minutes)  [Minimize]")
    ax.set_title("Multi-Objective Optuna HPO: Pareto Front (Accuracy vs Latency)", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
