"""Statistical Champion/Challenger Promotion Gate (Paired Bootstrap + Slices + Conformal + SLA)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl
from loguru import logger
from sklearn.metrics import root_mean_squared_error

from cloudpulse.evaluation.time_cv import compute_operational_slices

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class GatePolicy:
    """Configurable quantitative thresholds for automated model promotion."""

    alpha_p_value: float = 0.05
    min_improvement_pct: float = 0.5
    max_slice_degradation_pct: float = 5.0
    min_conformal_coverage: float = 0.85
    max_conformal_coverage: float = 0.96
    max_p95_latency_ms: float = 15.0
    n_bootstrap: int = 400


@dataclass(frozen=True)
class PromotionDecision:
    """Auditable outcome of the multi-criteria statistical promotion gate."""

    approved: bool
    champion_rmse: float
    challenger_rmse: float
    improvement_pct: float
    p_value: float
    boot_deltas: list[float]
    worst_slice_name: str
    worst_slice_degradation_pct: float
    conformal_coverage: float
    challenger_p95_ms: float
    checks: dict[str, bool]
    reasons: list[str]
    champion_slices: dict[str, float]
    challenger_slices: dict[str, float]


def paired_bootstrap_rmse_test(
    y_true: np.ndarray,
    pred_champ: np.ndarray,
    pred_chall: np.ndarray,
    n_resamples: int = 400,
    seed: int = 42,
) -> tuple[float, np.ndarray]:
    """One-sided paired bootstrap test: H1 = challenger has strictly lower RMSE than champion."""
    rng = np.random.default_rng(seed)
    sq_champ = (y_true - pred_champ) ** 2
    sq_chall = (y_true - pred_chall) ** 2
    n = len(y_true)

    idx = rng.integers(0, n, size=(n_resamples, n))
    rmse_champ_b = np.sqrt(sq_champ[idx].mean(axis=1))
    rmse_chall_b = np.sqrt(sq_chall[idx].mean(axis=1))
    # Positive delta means challenger is BETTER (lower RMSE)
    deltas = rmse_champ_b - rmse_chall_b
    p_value = float(np.mean(deltas <= 0.0))
    return round(p_value, 4), deltas


def evaluate_promotion_gate(
    y_true: np.ndarray,
    pred_champ: np.ndarray,
    pred_chall: np.ndarray,
    df_oot: pl.DataFrame,
    challenger_conformal_coverage: float,
    challenger_p95_ms: float,
    policy: GatePolicy | None = None,
    seed: int = 42,
    figures_dir: Path | None = None,
    fig_name: str = "v04_promotion_gate.png",
) -> PromotionDecision:
    """Evaluate all 4 production promotion gates and return a structured decision."""
    # TODO 1 (Lab04): Реалізуйте 4-Gate Promotion Gate (Global MAE, Paired Bootstrap, Slice Guardrail, Latency SLA).
    raise NotImplementedError("TODO 1 (Lab04): Реалізуйте 4-Gate Promotion Gate (Global MAE, Paired Bootstrap, Slice Guardrail, Latency SLA).")


def _plot_promotion_gate(deltas: np.ndarray, decision: PromotionDecision, out_path: Path) -> None:
    """Render 2-panel Paired Bootstrap distribution and Slice Guardrail comparison."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=140)

    color = "#16a34a" if decision.approved else "#dc2626"
    ax1.hist(deltas, bins=35, color=color, alpha=0.78, edgecolor="white")
    ax1.axvline(0.0, color="black", ls="--", lw=1.8, label="Zero Improvement (H0)")
    ax1.axvline(float(np.mean(deltas)), color="#1d4ed8", lw=2.0, label=f"Mean Δ = {np.mean(deltas):+.3f}m")
    status = "APPROVED" if decision.approved else "REJECTED"
    ax1.set_title(f"Paired Bootstrap ΔRMSE ({status}, p={decision.p_value:.4f})", fontweight="bold")
    ax1.set_xlabel("RMSE(Champion) - RMSE(Challenger) [Positive = Better]")
    ax1.set_ylabel("Bootstrap Resamples")
    ax1.legend()
    ax1.grid(axis="y", ls="--", alpha=0.4)

    keys = list(decision.champion_slices.keys())
    x = np.arange(len(keys))
    w = 0.36
    c_vals = [decision.champion_slices[k] for k in keys]
    ch_vals = [decision.challenger_slices.get(k, 0.0) for k in keys]
    ax2.bar(x - w / 2, c_vals, width=w, label="@champion", color="#64748b")
    ax2.bar(x + w / 2, ch_vals, width=w, label="@challenger", color=color)
    ax2.set_xticks(x)
    ax2.set_xticklabels(keys, rotation=18)
    ax2.set_ylabel("OOT RMSE (min)")
    ax2.set_title("Slice Guardrail Audit (@champion vs @challenger)", fontweight="bold")
    ax2.grid(axis="y", ls="--", alpha=0.4)
    ax2.legend()

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
