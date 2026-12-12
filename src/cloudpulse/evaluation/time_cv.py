"""Multi-model Expanding-Window Time-Series CV, Bootstrap 95% CI, and Slice Analysis."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
import numpy as np
import polars as pl
from loguru import logger
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cloudpulse.data.profiler import AIRPORT_ZONES
from cloudpulse.evaluation.perf import (
    LatencyProfile,
    benchmark_inference_latency,
    plot_accuracy_latency_tradeoff,
)
from cloudpulse.features.basic import build_basic_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class ModelBenchmarkResult:
    """Comprehensive Expanding-CV, OOT Bootstrap CI, Slice, and Latency result for one model."""

    model_name: str
    cv_rmse_mean: float
    cv_rmse_std: float
    oot_rmse: float
    oot_rmse_ci_low: float
    oot_rmse_ci_high: float
    oot_mae: float
    oot_p95_abs_err: float
    fit_seconds: float
    slice_rmse: dict[str, float]
    latency: LatencyProfile


def _make_model_zoo(seed: int) -> dict[str, Any]:
    """Return 4 diverse deterministic model families for fair comparison."""
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge_linear": Pipeline(
            [("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0, random_state=seed))]
        ),
        "hist_gb_sklearn": HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.06,
            max_leaf_nodes=31,
            random_state=seed,
        ),
        "lightgbm": lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            deterministic=True,
            force_col_wise=True,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def bootstrap_rmse_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute non-parametric 95% bootstrap confidence interval for RMSE."""
    rng = np.random.default_rng(seed)
    sq_err = (y_true - y_pred) ** 2
    n = len(sq_err)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_rmses = np.sqrt(sq_err[idx].mean(axis=1))
    low, high = np.percentile(boot_rmses, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def compute_operational_slices(
    df_val: pl.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute RMSE across 5 operational slices including JFK/LGA airports."""
    hours = df_val["tpep_pickup_datetime"].dt.hour().to_numpy()
    weekdays = df_val["tpep_pickup_datetime"].dt.weekday().to_numpy()
    pu = df_val["PULocationID"].to_numpy()
    do = df_val["DOLocationID"].to_numpy()

    masks: dict[str, np.ndarray] = {
        "night_00_06": (hours >= 0) & (hours < 6),
        "rush_hour": ((hours >= 8) & (hours <= 10)) | ((hours >= 17) & (hours <= 19)),
        "midday_11_16": (hours >= 11) & (hours <= 16),
        "weekend": weekdays >= 6,
        "airport_jfk_lga": np.isin(pu, AIRPORT_ZONES) | np.isin(do, AIRPORT_ZONES),
    }
    out: dict[str, float] = {}
    for name, mask in masks.items():
        if int(mask.sum()) >= 10:
            out[name] = round(float(root_mean_squared_error(y_true[mask], y_pred[mask])), 3)
    return out


def run_expanding_cv_benchmark(
    df_train: pl.DataFrame,
    df_val: pl.DataFrame,
    seed: int = 42,
    n_cv_folds: int = 3,
    n_bootstrap: int = 200,
    sla_ms: float = 15.0,
    figures_dir: Path | None = None,
) -> list[ModelBenchmarkResult]:
    """Run Expanding-Window Time-Series CV + OOT Bootstrap CI + Latency benchmark for 4 models."""
    df_sorted = df_train.sort("tpep_pickup_datetime")
    x_tr_all, y_tr_all, _ = build_basic_features(df_sorted)
    x_va_all, y_va_all, _ = build_basic_features(df_val)

    n_total = len(y_tr_all)
    chunk = n_total // (n_cv_folds + 1)

    results: list[ModelBenchmarkResult] = []
    for name in _make_model_zoo(seed):
        fold_rmses: list[float] = []
        for fold in range(1, n_cv_folds + 1):
            tr_end = chunk * fold
            va_end = min(chunk * (fold + 1), n_total)
            if va_end <= tr_end + 10:
                continue
            model_fold = _make_model_zoo(seed)[name]
            model_fold.fit(x_tr_all[:tr_end], y_tr_all[:tr_end])
            p_fold = np.asarray(model_fold.predict(x_tr_all[tr_end:va_end]), dtype=np.float32)
            fold_rmses.append(float(root_mean_squared_error(y_tr_all[tr_end:va_end], p_fold)))

        # Final fit on full train month -> OOT evaluation on next month
        model = _make_model_zoo(seed)[name]
        t0 = time.perf_counter()
        model.fit(x_tr_all, y_tr_all)
        fit_sec = round(time.perf_counter() - t0, 3)

        y_pred = np.asarray(model.predict(x_va_all), dtype=np.float32)
        oot_rmse = round(float(root_mean_squared_error(y_va_all, y_pred)), 4)
        oot_mae = round(float(mean_absolute_error(y_va_all, y_pred)), 4)
        p95_err = round(float(np.percentile(np.abs(y_va_all - y_pred), 95)), 3)
        ci_low, ci_high = bootstrap_rmse_ci(y_va_all, y_pred, n_resamples=n_bootstrap, seed=seed)
        slices = compute_operational_slices(df_val, y_va_all, y_pred)
        lat = benchmark_inference_latency(model, name, x_va_all[:512])

        res = ModelBenchmarkResult(
            model_name=name,
            cv_rmse_mean=round(float(np.mean(fold_rmses)), 4),
            cv_rmse_std=round(float(np.std(fold_rmses)), 4),
            oot_rmse=oot_rmse,
            oot_rmse_ci_low=ci_low,
            oot_rmse_ci_high=ci_high,
            oot_mae=oot_mae,
            oot_p95_abs_err=p95_err,
            fit_seconds=fit_sec,
            slice_rmse=slices,
            latency=lat,
        )
        results.append(res)
        logger.info(
            "Benchmark {:16s} | CV={:.3f}±{:.3f} | OOT={:.3f} [{:.3f}, {:.3f}] | p95={:.2f}ms",
            name,
            res.cv_rmse_mean,
            res.cv_rmse_std,
            res.oot_rmse,
            res.oot_rmse_ci_low,
            res.oot_rmse_ci_high,
            res.latency.single_p95_ms,
        )

    if figures_dir is not None:
        _plot_model_benchmark(results, figures_dir / "v01_model_benchmark.png")
        plot_accuracy_latency_tradeoff(
            model_names=[r.model_name for r in results],
            oot_rmses=[r.oot_rmse for r in results],
            p95_latencies_ms=[r.latency.single_p95_ms for r in results],
            sla_ms=sla_ms,
            out_path=figures_dir / "v01_accuracy_latency_tradeoff.png",
        )

    return results


def _plot_model_benchmark(results: list[ModelBenchmarkResult], out_path: Path) -> None:
    """Render 2-panel comparison: OOT RMSE with 95% Bootstrap CI + Slice RMSE heatmap/bars."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), dpi=140)

    names = [r.model_name for r in results]
    rmses = [r.oot_rmse for r in results]
    err_low = [r.oot_rmse - r.oot_rmse_ci_low for r in results]
    err_high = [r.oot_rmse_ci_high - r.oot_rmse for r in results]
    palette = ["#94a3b8", "#f59e0b", "#3b82f6", "#16a34a"]

    bars = ax1.bar(names, rmses, yerr=[err_low, err_high], capsize=5, color=palette[: len(names)])
    ax1.set_title("OOT RMSE with 95% Bootstrap CI", fontweight="bold")
    ax1.set_ylabel("RMSE (minutes)")
    ax1.grid(axis="y", ls="--", alpha=0.4)
    ax1.tick_params(axis="x", rotation=15)
    for bar, r in zip(bars, results, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.18,
            f"{r.oot_rmse:.2f}",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    # Panel 2: Grouped bar chart across operational slices
    slice_keys = list(results[-1].slice_rmse.keys())
    x_pos = np.arange(len(slice_keys))
    width = 0.8 / max(len(results), 1)
    for i, r in enumerate(results):
        vals = [r.slice_rmse.get(k, 0.0) for k in slice_keys]
        ax2.bar(x_pos + i * width, vals, width=width, label=r.model_name, color=palette[i])
    ax2.set_xticks(x_pos + width * (len(results) - 1) / 2)
    ax2.set_xticklabels(slice_keys, rotation=18)
    ax2.set_title("RMSE Across Operational Slices", fontweight="bold")
    ax2.set_ylabel("RMSE (minutes)")
    ax2.grid(axis="y", ls="--", alpha=0.4)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
