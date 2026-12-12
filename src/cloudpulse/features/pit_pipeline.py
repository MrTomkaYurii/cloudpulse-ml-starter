"""Point-in-Time (PIT) Feature Pipeline without temporal leakage + Online Feature Store export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import polars as pl
from loguru import logger
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from cloudpulse.data.loader import FORBIDDEN_LEAKAGE_COLUMNS
from cloudpulse.evaluation.time_cv import compute_operational_slices
from cloudpulse.features.basic import BASIC_FEATURE_COLUMNS, TARGET_COLUMN, build_basic_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PIT_EXTRA_FEATURES: list[str] = [
    "pu_zone_trips_1h",
    "pu_zone_mean_eta_1h",
    "pu_zone_trips_24h",
    "pu_zone_mean_eta_24h",
    "route_past_count",
    "route_bayesian_eta",
]

PIT_FEATURE_COLUMNS: list[str] = BASIC_FEATURE_COLUMNS + PIT_EXTRA_FEATURES


@dataclass(frozen=True)
class AblationComparison:
    """Side-by-side comparison of v0.1 basic features vs v0.2 Point-in-Time features."""

    v01_rmse: float
    v01_mae: float
    v02_rmse: float
    v02_mae: float
    rmse_improvement_min: float
    rmse_improvement_pct: float
    v01_slices: dict[str, float]
    v02_slices: dict[str, float]


def build_pit_dataframe(
    df: pl.DataFrame,
    short_window: str = "1h",
    long_window: str = "24h",
    prior_weight: float = 20.0,
    global_prior_eta: float | None = None,
) -> pl.DataFrame:
    """Compute strictly causal Point-in-Time rolling & route features (t_j < t_i, zero leakage)."""
    sorted_df = df.sort(["tpep_pickup_datetime", "PULocationID", "DOLocationID"]).with_row_index("_row_id")

    prior_eta = (
        float(global_prior_eta)
        if global_prior_eta is not None
        else float(np.median(sorted_df[TARGET_COLUMN].to_numpy()))
    )

    # Strictly causal rolling windows over pickup timestamp (closed="left" excludes current event!)
    by_zone = sorted_df.sort(["PULocationID", "tpep_pickup_datetime", "_row_id"])
    with_rolling = by_zone.with_columns(
        pl.col(TARGET_COLUMN)
        .count()
        .rolling(index_column="tpep_pickup_datetime", period=short_window, closed="left")
        .over("PULocationID")
        .fill_null(0)
        .cast(pl.Float32)
        .alias("pu_zone_trips_1h"),
        pl.col(TARGET_COLUMN)
        .mean()
        .rolling(index_column="tpep_pickup_datetime", period=short_window, closed="left")
        .over("PULocationID")
        .fill_null(prior_eta)
        .cast(pl.Float32)
        .alias("pu_zone_mean_eta_1h"),
        pl.col(TARGET_COLUMN)
        .count()
        .rolling(index_column="tpep_pickup_datetime", period=long_window, closed="left")
        .over("PULocationID")
        .fill_null(0)
        .cast(pl.Float32)
        .alias("pu_zone_trips_24h"),
        pl.col(TARGET_COLUMN)
        .mean()
        .rolling(index_column="tpep_pickup_datetime", period=long_window, closed="left")
        .over("PULocationID")
        .fill_null(prior_eta)
        .cast(pl.Float32)
        .alias("pu_zone_mean_eta_24h"),
    )

    # Strictly causal expanding Bayesian-smoothed route mean: shift(1) excludes current row!
    by_route = with_rolling.sort(["PULocationID", "DOLocationID", "tpep_pickup_datetime", "_row_id"])
    with_route = (
        by_route.with_columns(
            (pl.col(TARGET_COLUMN).cum_sum().shift(1).over(["PULocationID", "DOLocationID"]))
            .fill_null(0.0)
            .alias("_route_cum_sum"),
            (pl.col(TARGET_COLUMN).cum_count().shift(1).over(["PULocationID", "DOLocationID"]))
            .fill_null(0)
            .cast(pl.Float64)
            .alias("route_past_count"),
        )
        .with_columns(
            (
                (pl.col("_route_cum_sum") + prior_weight * prior_eta)
                / (pl.col("route_past_count") + prior_weight)
            )
            .cast(pl.Float32)
            .alias("route_bayesian_eta"),
            pl.col("tpep_pickup_datetime").dt.hour().alias("pickup_hour"),
            pl.col("tpep_pickup_datetime").dt.weekday().alias("pickup_dayofweek"),
        )
        .with_columns(
            (pl.col("pickup_dayofweek") >= 6).cast(pl.Int8).alias("is_weekend"),
            (2.0 * np.pi * pl.col("pickup_hour") / 24.0).sin().alias("hour_sin"),
            (2.0 * np.pi * pl.col("pickup_hour") / 24.0).cos().alias("hour_cos"),
        )
        .sort("_row_id")
        .drop(["_row_id", "_route_cum_sum"])
    )

    leaked = set(PIT_FEATURE_COLUMNS).intersection(FORBIDDEN_LEAKAGE_COLUMNS)
    if leaked:
        raise RuntimeError(f"Target leakage detected in PIT features: {sorted(leaked)}")
    return with_route


def extract_pit_matrices(pit_df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract float32 numpy X, y arrays from a PIT-enriched DataFrame."""
    x_mat = pit_df.select(PIT_FEATURE_COLUMNS).to_numpy().astype(np.float32)
    y_vec = pit_df.select(TARGET_COLUMN).to_numpy().ravel().astype(np.float32)
    return x_mat, y_vec, list(PIT_FEATURE_COLUMNS)


def export_online_zone_features(pit_df: pl.DataFrame, out_path: Path) -> Path:
    """Materialize latest per-zone snapshot for <5ms Online Feature Store lookup (Lab04–Lab05)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    latest_zones = (
        pit_df.sort("tpep_pickup_datetime")
        .group_by("PULocationID")
        .agg(
            pl.col("pu_zone_trips_1h").last().alias("pu_zone_trips_1h"),
            pl.col("pu_zone_mean_eta_1h").last().alias("pu_zone_mean_eta_1h"),
            pl.col("pu_zone_trips_24h").last().alias("pu_zone_trips_24h"),
            pl.col("pu_zone_mean_eta_24h").last().alias("pu_zone_mean_eta_24h"),
            pl.col("tpep_pickup_datetime").max().alias("feature_timestamp"),
        )
        .sort("PULocationID")
    )
    latest_zones.write_parquet(out_path)
    logger.info("Exported {} online zone feature rows -> {}", latest_zones.height, out_path)
    return out_path


def run_pit_ablation_study(
    df_train: pl.DataFrame,
    df_val: pl.DataFrame,
    seed: int = 42,
    figures_dir: Path | None = None,
) -> AblationComparison:
    """Compare v0.1 (9 basic features) vs v0.2 (15 causal PIT features) on identical OOT split."""
    params = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": -1,
        "verbose": -1,
    }

    # v0.1 Basic
    x_tr_b, y_tr_b, _ = build_basic_features(df_train)
    x_va_b, y_va_b, _ = build_basic_features(df_val)
    m_b = lgb.LGBMRegressor(**params)  # type: ignore[arg-type]
    m_b.fit(x_tr_b, y_tr_b)
    p_b = np.asarray(m_b.predict(x_va_b), dtype=np.float32)
    v01_rmse = float(root_mean_squared_error(y_va_b, p_b))
    v01_mae = float(mean_absolute_error(y_va_b, p_b))
    v01_slices = compute_operational_slices(df_val, y_va_b, p_b)

    # v0.2 PIT (strictly causal: compute jointly in chronological order so val only sees past!)
    global_prior = float(np.median(df_train[TARGET_COLUMN].to_numpy()))
    combined = pl.concat(
        [
            df_train.with_columns(pl.lit("train").alias("_split")),
            df_val.with_columns(pl.lit("val").alias("_split")),
        ],
        how="diagonal_relaxed",
    )
    pit_all = build_pit_dataframe(combined, global_prior_eta=global_prior)
    pit_tr = pit_all.filter(pl.col("_split") == "train").drop("_split")
    pit_va = pit_all.filter(pl.col("_split") == "val").drop("_split")

    x_tr_p, y_tr_p, _ = extract_pit_matrices(pit_tr)
    x_va_p, y_va_p, _ = extract_pit_matrices(pit_va)
    m_p = lgb.LGBMRegressor(**params)  # type: ignore[arg-type]
    m_p.fit(x_tr_p, y_tr_p)
    p_p = np.asarray(m_p.predict(x_va_p), dtype=np.float32)
    v02_rmse = float(root_mean_squared_error(y_va_p, p_p))
    v02_mae = float(mean_absolute_error(y_va_p, p_p))
    v02_slices = compute_operational_slices(pit_va, y_va_p, p_p)

    diff = v01_rmse - v02_rmse
    pct = 100.0 * diff / max(v01_rmse, 1e-6)
    comp = AblationComparison(
        v01_rmse=round(v01_rmse, 4),
        v01_mae=round(v01_mae, 4),
        v02_rmse=round(v02_rmse, 4),
        v02_mae=round(v02_mae, 4),
        rmse_improvement_min=round(diff, 4),
        rmse_improvement_pct=round(pct, 2),
        v01_slices=v01_slices,
        v02_slices=v02_slices,
    )
    if figures_dir is not None:
        _plot_ablation(comp, figures_dir / "v02_pit_ablation.png")

    logger.info(
        "PIT Ablation | v0.1 RMSE={:.4f} -> v0.2 RMSE={:.4f} (improvement={:+.4f} min / {:+.2f}%)",
        comp.v01_rmse,
        comp.v02_rmse,
        comp.rmse_improvement_min,
        comp.rmse_improvement_pct,
    )
    return comp


def _plot_ablation(comp: AblationComparison, out_path: Path) -> None:
    """Render side-by-side slice RMSE comparison between v0.1 basic and v0.2 PIT features."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["GLOBAL"] + list(comp.v02_slices.keys())
    v01_vals = [comp.v01_rmse] + [comp.v01_slices.get(k, 0.0) for k in comp.v02_slices]
    v02_vals = [comp.v02_rmse] + [comp.v02_slices.get(k, 0.0) for k in comp.v02_slices]

    x = np.arange(len(keys))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.0), dpi=140)
    b1 = ax.bar(x - w / 2, v01_vals, width=w, label="v0.1 Basic (9 features)", color="#94a3b8")
    b2 = ax.bar(x + w / 2, v02_vals, width=w, label="v0.2 Causal PIT (15 features)", color="#16a34a")

    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=15)
    ax.set_ylabel("OOT RMSE (minutes)")
    ax.set_title(
        f"Feature Engineering Ablation: v0.1 vs v0.2 Causal PIT "
        f"(Global Δ = -{comp.rmse_improvement_min:.3f} min / {comp.rmse_improvement_pct:+.2f}%)",
        fontweight="bold",
    )
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.08,
                f"{bar.get_height():.2f}",
                ha="center",
                fontsize=8,
                fontweight="bold",
            )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
