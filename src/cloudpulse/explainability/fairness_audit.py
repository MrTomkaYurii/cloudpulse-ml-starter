"""Responsible AI Slice Fairness Audit across geographic and temporal subgroups (v0.9)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from cloudpulse.data.profiler import AIRPORT_ZONES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MIDTOWN_CORE_ZONES = (161, 162, 163, 164, 170, 186, 230, 234, 236, 237)


@dataclass(frozen=True)
class SliceFairnessMetric:
    """Error and signed bias statistics for a single operational subgroup."""

    slice_name: str
    count: int
    rmse: float
    mae: float
    signed_bias_min: float


@dataclass(frozen=True)
class FairnessAuditReport:
    """Fairness disparity audit across geographic & temporal slices (SageMaker Clarify analog)."""

    slices: list[SliceFairnessMetric]
    max_rmse_slice: str
    min_rmse_slice: str
    disparity_ratio: float
    disparity_threshold: float
    fairness_warning: bool


def run_fairness_audit(
    df_eval: pl.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    global_shap: list[tuple[str, float]] | None = None,
    disparity_threshold: float = 1.40,
    figures_dir: Path | None = None,
) -> FairnessAuditReport:
    """Audit RMSE, MAE, signed bias, and Max-to-Min RMSE Disparity Ratio across slices."""
    # TODO 2 (Lab09): Реалізуйте Slice Fairness Audit (Disparity Ratio та Signed Bias).
    raise NotImplementedError("TODO 2 (Lab09): Реалізуйте Slice Fairness Audit (Disparity Ratio та Signed Bias).")


def _plot_shap_and_fairness(
    report: FairnessAuditReport,
    global_shap: list[tuple[str, float]],
    out_path: Path,
) -> None:
    """Render 2-panel TreeSHAP Global Importance and Slice Fairness Disparity chart."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=140)

    if global_shap:
        top = global_shap[:10][::-1]
        ax1.barh([k for k, _ in top], [v for _, v in top], color="#2563eb", alpha=0.88)
        ax1.set_title("Global TreeSHAP Importance (Mean |SHAP| min)", fontweight="bold")
        ax1.set_xlabel("Mean |SHAP value| (minutes)")
        ax1.grid(axis="x", ls="--", alpha=0.4)

    names = [s.slice_name for s in report.slices]
    rmses = [s.rmse for s in report.slices]
    colors = ["#dc2626" if s.slice_name == report.max_rmse_slice else "#0d9488" for s in report.slices]
    ax2.barh(names[::-1], rmses[::-1], color=colors[::-1], alpha=0.88)
    ax2.set_title(
        f"Slice Fairness Audit (Disparity={report.disparity_ratio:.2f}x, "
        f"{'WARNING' if report.fairness_warning else 'OK'})",
        fontweight="bold",
    )
    ax2.set_xlabel("Subgroup RMSE (minutes)")
    ax2.grid(axis="x", ls="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
