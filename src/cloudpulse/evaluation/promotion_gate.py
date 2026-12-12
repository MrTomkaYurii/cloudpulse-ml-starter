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
    pol = policy or GatePolicy()
    champ_rmse = float(root_mean_squared_error(y_true, pred_champ))
    chall_rmse = float(root_mean_squared_error(y_true, pred_chall))
    imp_pct = 100.0 * (champ_rmse - chall_rmse) / max(champ_rmse, 1e-6)

    p_val, deltas = paired_bootstrap_rmse_test(
        y_true, pred_champ, pred_chall, n_resamples=pol.n_bootstrap, seed=seed
    )

    champ_slices = compute_operational_slices(df_oot, y_true, pred_champ)
    chall_slices = compute_operational_slices(df_oot, y_true, pred_chall)

    worst_slice = "none"
    worst_deg_pct = -999.0
    for s_name, c_rmse in champ_slices.items():
        if s_name in chall_slices:
            deg = 100.0 * (chall_slices[s_name] - c_rmse) / max(c_rmse, 1e-6)
            if deg > worst_deg_pct:
                worst_deg_pct = deg
                worst_slice = s_name
    if worst_deg_pct == -999.0:
        worst_deg_pct = 0.0

    checks = {
        "statistical_significance": (p_val < pol.alpha_p_value) and (imp_pct >= pol.min_improvement_pct),
        "slice_guardrail": worst_deg_pct <= pol.max_slice_degradation_pct,
        "conformal_coverage": (
            pol.min_conformal_coverage <= challenger_conformal_coverage <= pol.max_conformal_coverage
        ),
        "latency_sla": challenger_p95_ms <= pol.max_p95_latency_ms,
    }

    reasons: list[str] = []
    if not checks["statistical_significance"]:
        reasons.append(
            f"Stat gate failed: improvement={imp_pct:+.2f}% (min {pol.min_improvement_pct}%), p={p_val:.4f}"
        )
    if not checks["slice_guardrail"]:
        reasons.append(
            f"Slice guardrail failed on '{worst_slice}': degradation={worst_deg_pct:+.2f}% "
            f"(max {pol.max_slice_degradation_pct}%)"
        )
    if not checks["conformal_coverage"]:
        reasons.append(
            f"Conformal coverage {challenger_conformal_coverage:.2%} outside "
            f"[{pol.min_conformal_coverage:.0%}, {pol.max_conformal_coverage:.0%}]"
        )
    if not checks["latency_sla"]:
        reasons.append(f"Latency SLA failed: p95={challenger_p95_ms:.2f}ms > {pol.max_p95_latency_ms:.1f}ms")

    approved = all(checks.values())
    if approved:
        reasons.append("ALL 4 GATES PASSED: Challenger promoted to @champion.")

    decision = PromotionDecision(
        approved=approved,
        champion_rmse=round(champ_rmse, 4),
        challenger_rmse=round(chall_rmse, 4),
        improvement_pct=round(imp_pct, 2),
        p_value=p_val,
        boot_deltas=[round(float(x), 4) for x in deltas[:100]],
        worst_slice_name=worst_slice,
        worst_slice_degradation_pct=round(worst_deg_pct, 2),
        conformal_coverage=round(challenger_conformal_coverage, 4),
        challenger_p95_ms=round(challenger_p95_ms, 3),
        checks=checks,
        reasons=reasons,
        champion_slices=champ_slices,
        challenger_slices=chall_slices,
    )

    if figures_dir is not None:
        _plot_promotion_gate(deltas, decision, figures_dir / fig_name)

    logger.info(
        "Promotion Gate -> {} | Champ={:.4f} vs Chall={:.4f} ({:+.2f}%, p={:.4f})",
        "APPROVED" if approved else "REJECTED",
        champ_rmse,
        chall_rmse,
        imp_pct,
        p_val,
    )
    return decision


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
