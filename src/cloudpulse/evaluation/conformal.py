"""Distribution-free Split Conformal Prediction for guaranteed ETA uncertainty intervals (v0.3)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

from cloudpulse.data.profiler import AIRPORT_ZONES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class ConformalCalibration:
    """Calibrated Split Conformal quantile and empirical coverage diagnostics."""

    alpha: float
    target_coverage: float
    quantile_q: float
    empirical_coverage: float
    avg_interval_width_min: float
    n_calibration: int
    n_test: int
    slice_coverage: dict[str, float]


def calibrate_split_conformal(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Compute finite-sample corrected Split Conformal quantile q_{1-alpha}."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    scores = np.abs(y_cal_true - y_cal_pred)
    n = len(scores)
    level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def predict_intervals(
    y_pred: np.ndarray,
    quantile_q: float,
    min_eta: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return lower and upper prediction interval bounds clipped at min_eta."""
    low = np.maximum(y_pred - quantile_q, min_eta)
    high = y_pred + quantile_q
    return low, high


def evaluate_conformal(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    y_test_true: np.ndarray,
    y_test_pred: np.ndarray,
    df_test: pl.DataFrame | None = None,
    alpha: float = 0.10,
) -> ConformalCalibration:
    """Calibrate Split Conformal quantile and evaluate global & per-slice empirical coverage."""
    q = calibrate_split_conformal(y_cal_true, y_cal_pred, alpha=alpha)
    low, high = predict_intervals(y_test_pred, q)
    covered = (y_test_true >= low) & (y_test_true <= high)
    emp_cov = float(np.mean(covered))
    avg_width = float(np.mean(high - low))

    slice_cov: dict[str, float] = {}
    if df_test is not None:
        hours = df_test["tpep_pickup_datetime"].dt.hour().to_numpy()
        weekdays = df_test["tpep_pickup_datetime"].dt.weekday().to_numpy()
        pu = df_test["PULocationID"].to_numpy()
        do = df_test["DOLocationID"].to_numpy()
        masks = {
            "night_00_06": (hours >= 0) & (hours < 6),
            "rush_hour": ((hours >= 8) & (hours <= 10)) | ((hours >= 17) & (hours <= 19)),
            "midday_11_16": (hours >= 11) & (hours <= 16),
            "weekend": weekdays >= 6,
            "airport_jfk_lga": np.isin(pu, AIRPORT_ZONES) | np.isin(do, AIRPORT_ZONES),
        }
        for name, mask in masks.items():
            if int(mask.sum()) >= 10:
                slice_cov[name] = round(float(np.mean(covered[mask])), 4)

    return ConformalCalibration(
        alpha=alpha,
        target_coverage=round(1.0 - alpha, 4),
        quantile_q=round(q, 4),
        empirical_coverage=round(emp_cov, 4),
        avg_interval_width_min=round(avg_width, 4),
        n_calibration=int(len(y_cal_true)),
        n_test=int(len(y_test_true)),
        slice_coverage=slice_cov,
    )


def save_conformal_artifact(cal: ConformalCalibration, out_path: Path) -> Path:
    """Persist calibrated conformal quantile and diagnostics to JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(cal), indent=2), encoding="utf-8")
    return out_path


def plot_conformal_diagnostics(
    calibrations: list[ConformalCalibration],
    primary_90: ConformalCalibration,
    out_path: Path,
) -> None:
    """Render 2-panel Conformal Prediction diagnostic: Target vs Empirical & Per-Slice Coverage."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=140)

    # Panel 1: Target vs Empirical Coverage across alphas
    targets = [c.target_coverage * 100 for c in calibrations]
    emps = [c.empirical_coverage * 100 for c in calibrations]
    widths = [c.avg_interval_width_min for c in calibrations]
    ax1.plot([75, 98], [75, 98], ls="--", color="#64748b", label="Ideal Coverage (y = x)")
    ax1.scatter(targets, emps, s=130, color="#2563eb", zorder=4)
    for t, e, w in zip(targets, emps, widths, strict=True):
        ax1.annotate(
            f"{e:.1f}%\n(±{w / 2:.1f}m)",
            (t, e),
            textcoords="offset points",
            xytext=(6, -12),
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xlabel("Target Confidence Level (%)")
    ax1.set_ylabel("Empirical OOT Coverage (%)")
    ax1.set_title("Split Conformal Calibration Curve (Blind OOT)", fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend()

    # Panel 2: Per-slice coverage for 90% target
    s_keys = list(primary_90.slice_coverage.keys())
    s_vals = [primary_90.slice_coverage[k] * 100 for k in s_keys]
    colors = ["#dc2626" if v < 85.0 else "#16a34a" for v in s_vals]
    bars = ax2.bar(s_keys, s_vals, color=colors, alpha=0.88)
    ax2.axhline(90.0, color="#1d4ed8", ls="--", lw=1.6, label="Target 90%")
    ax2.set_ylim(50, 102)
    ax2.set_ylabel("Empirical Coverage (%)")
    ax2.set_title("90% Interval Coverage Across Operational Slices", fontweight="bold")
    ax2.tick_params(axis="x", rotation=18)
    ax2.grid(axis="y", ls="--", alpha=0.4)
    ax2.legend()
    for bar, v in zip(bars, s_vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{v:.1f}%",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
