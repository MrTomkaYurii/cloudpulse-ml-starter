"""Empirical audit of 5 common ML engineering defects from the messy notebook."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
import numpy as np
import polars as pl
from loguru import logger
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from cloudpulse.features.basic import BASIC_FEATURE_COLUMNS, build_basic_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class DefectScenarioResult:
    """Outcome of a single defect simulation vs the honest OOT baseline."""

    scenario_id: str
    description: str
    rmse: float
    mae: float
    delta_vs_clean_rmse: float
    verdict: str


def run_defect_audit(
    df_train_raw: pl.DataFrame,
    df_val_clean: pl.DataFrame,
    df_train_clean: pl.DataFrame,
    seed: int = 42,
    figures_dir: Path | None = None,
) -> list[DefectScenarioResult]:
    """Quantify how each notebook defect distorts RMSE compared to the honest OOT baseline."""
    x_tr_clean, y_tr_clean, _ = build_basic_features(df_train_clean)
    x_va_clean, y_va_clean, _ = build_basic_features(df_val_clean)

    lgb_params: dict[str, Any] = {
        "n_estimators": 120,
        "learning_rate": 0.06,
        "num_leaves": 31,
        "random_state": seed,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }

    # 5. Honest OOT Baseline (Reference)
    m_clean = lgb.LGBMRegressor(**lgb_params)
    m_clean.fit(x_tr_clean, y_tr_clean)
    p_clean = np.asarray(m_clean.predict(x_va_clean), dtype=np.float32)
    clean_rmse = float(root_mean_squared_error(y_va_clean, p_clean))
    clean_mae = float(mean_absolute_error(y_va_clean, p_clean))

    results: list[DefectScenarioResult] = []

    # 1. Defect: Target leakage via total_amount (post-trip column!)
    if "total_amount" in df_train_clean.columns and "total_amount" in df_val_clean.columns:
        x_tr_leak = np.column_stack(
            [
                x_tr_clean,
                df_train_clean["total_amount"].fill_null(0.0).to_numpy().astype(np.float32),
            ]
        )
        x_va_leak = np.column_stack(
            [x_va_clean, df_val_clean["total_amount"].fill_null(0.0).to_numpy().astype(np.float32)]
        )
        m_leak = lgb.LGBMRegressor(**lgb_params)
        m_leak.fit(x_tr_leak, y_tr_clean)
        p_leak = np.asarray(m_leak.predict(x_va_leak), dtype=np.float32)
        leak_rmse = float(root_mean_squared_error(y_va_clean, p_leak))
        leak_mae = float(mean_absolute_error(y_va_clean, p_leak))
        results.append(
            DefectScenarioResult(
                scenario_id="1_target_leakage",
                description="Target leakage (total_amount included)",
                rmse=round(leak_rmse, 4),
                mae=round(leak_mae, 4),
                delta_vs_clean_rmse=round(leak_rmse - clean_rmse, 4),
                verdict="INVALID: Artificially low RMSE — unavailable at pickup time!",
            )
        )

    # 2. Defect: Training on unfiltered anomalies (no duration/distance bounds)
    df_unfilt = df_train_raw.with_columns(
        (
            (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds()
            / 60.0
        ).alias("duration_min"),
        pl.col("passenger_count").fill_null(1.0).cast(pl.Float64),
        pl.col("PULocationID").fill_null(0).cast(pl.Int64),
        pl.col("DOLocationID").fill_null(0).cast(pl.Int64),
        pl.col("trip_distance").fill_null(0.0).cast(pl.Float64),
    ).filter(pl.col("duration_min").is_finite())
    x_tr_unf, y_tr_unf, _ = build_basic_features(df_unfilt)
    m_unf = lgb.LGBMRegressor(**lgb_params)
    m_unf.fit(x_tr_unf, y_tr_unf)
    p_unf = np.asarray(m_unf.predict(x_va_clean), dtype=np.float32)
    unf_rmse = float(root_mean_squared_error(y_va_clean, p_unf))
    unf_mae = float(mean_absolute_error(y_va_clean, p_unf))
    results.append(
        DefectScenarioResult(
            scenario_id="2_unfiltered_outliers",
            description="No anomaly filtering on training set",
            rmse=round(unf_rmse, 4),
            mae=round(unf_mae, 4),
            delta_vs_clean_rmse=round(unf_rmse - clean_rmse, 4),
            verdict="DEGRADED: Extreme outliers corrupt tree splits on clean OOT data.",
        )
    )

    # 3. Defect: Preprocessing leakage (StandardScaler fit on Train+Val combined for Ridge)
    scaler_leak = StandardScaler()
    x_all_scaled = scaler_leak.fit_transform(np.vstack([x_tr_clean, x_va_clean]))
    x_tr_s, x_va_s = x_all_scaled[: len(x_tr_clean)], x_all_scaled[len(x_tr_clean) :]
    m_ridge = Ridge(alpha=10.0, random_state=seed)
    m_ridge.fit(x_tr_s, y_tr_clean)
    p_ridge = np.asarray(m_ridge.predict(x_va_s), dtype=np.float32)
    ridge_rmse = float(root_mean_squared_error(y_va_clean, p_ridge))
    ridge_mae = float(mean_absolute_error(y_va_clean, p_ridge))
    results.append(
        DefectScenarioResult(
            scenario_id="3_scaler_leakage_ridge",
            description="Scaler fit on full data + linear Ridge",
            rmse=round(ridge_rmse, 4),
            mae=round(ridge_mae, 4),
            delta_vs_clean_rmse=round(ridge_rmse - clean_rmse, 4),
            verdict="LEAKY + UNDERFIT: Distribution stats leaked from future month.",
        )
    )

    # 4. Defect: Naive random split inside training month instead of Out-of-Time
    x_r_tr, x_r_va, y_r_tr, y_r_va = train_test_split(
        x_tr_clean, y_tr_clean, test_size=0.2, random_state=seed, shuffle=True
    )
    m_rand = lgb.LGBMRegressor(**lgb_params)
    m_rand.fit(x_r_tr, y_r_tr)
    p_rand = np.asarray(m_rand.predict(x_r_va), dtype=np.float32)
    rand_rmse = float(root_mean_squared_error(y_r_va, p_rand))
    rand_mae = float(mean_absolute_error(y_r_va, p_rand))
    results.append(
        DefectScenarioResult(
            scenario_id="4_naive_random_split",
            description="Naive random 80/20 split (in-month)",
            rmse=round(rand_rmse, 4),
            mae=round(rand_mae, 4),
            delta_vs_clean_rmse=round(rand_rmse - clean_rmse, 4),
            verdict="OPTIMISTIC BIAS: Ignores inter-month temporal shift.",
        )
    )

    # 5. Reference Honest OOT
    results.append(
        DefectScenarioResult(
            scenario_id="5_clean_oot_baseline",
            description=f"Honest OOT LightGBM ({len(BASIC_FEATURE_COLUMNS)} clean features)",
            rmse=round(clean_rmse, 4),
            mae=round(clean_mae, 4),
            delta_vs_clean_rmse=0.0,
            verdict="VALID REFERENCE: Leakage-free Out-of-Time production estimate.",
        )
    )

    if figures_dir is not None:
        _plot_defect_audit(results, figures_dir / "v01_defect_audit.png")

    logger.info("Completed empirical defect audit across {} scenarios", len(results))
    return results


def _plot_defect_audit(results: list[DefectScenarioResult], out_path: Path) -> None:
    """Render horizontal bar chart comparing RMSE across defect scenarios."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [r.description for r in results]
    rmses = [r.rmse for r in results]
    colors = ["#dc2626" if r.scenario_id != "5_clean_oot_baseline" else "#16a34a" for r in results]

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=140)
    bars = ax.barh(labels[::-1], rmses[::-1], color=colors[::-1], alpha=0.88)
    ax.set_xlabel("Validation RMSE (minutes)")
    ax.set_title("Empirical Impact of ML Engineering Defects on RMSE", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, r in zip(bars, results[::-1], strict=True):
        sign = "+" if r.delta_vs_clean_rmse > 0 else ""
        delta_txt = (
            " (Reference)"
            if r.scenario_id == "5_clean_oot_baseline"
            else f" ({sign}{r.delta_vs_clean_rmse:.2f} min)"
        )
        ax.text(
            bar.get_width() + 0.12,
            bar.get_y() + bar.get_height() / 2,
            f"{r.rmse:.3f}{delta_txt}",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlim(0, max(rmses) * 1.32)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
