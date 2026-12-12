"""Statistical Data & Prediction Drift Monitor (KS, PSI, Wasserstein, Domain Classifier ROC-AUC)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl
from loguru import logger
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class FeatureDriftMetrics:
    """Univariate drift statistics for one numerical feature or prediction target."""

    feature: str
    ks_stat: float
    ks_p_value: float
    psi: float
    wasserstein: float
    ref_mean: float
    cur_mean: float
    drifted: bool


@dataclass(frozen=True)
class DriftReport:
    """Complete univariate + multivariate drift audit report."""

    reference_label: str
    current_label: str
    n_reference: int
    n_current: int
    features: list[FeatureDriftMetrics]
    n_drifted_features: int
    domain_classifier_auc: float
    overall_drift_detected: bool


def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using quantile bins from reference distribution."""
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    eps = 1e-6
    ref_p = np.clip(ref_counts / max(ref_counts.sum(), 1), eps, 1.0)
    cur_p = np.clip(cur_counts / max(cur_counts.sum(), 1), eps, 1.0)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def compute_domain_classifier_auc(
    ref_mat: np.ndarray,
    cur_mat: np.ndarray,
    seed: int = 42,
) -> float:
    """Train adversarial Domain Classifier (ref=0 vs cur=1); ROC-AUC > 0.65 signals multivariate shift."""
    n = min(len(ref_mat), len(cur_mat), 20_000)
    rng = np.random.default_rng(seed)
    idx_r = rng.choice(len(ref_mat), size=n, replace=False)
    idx_c = rng.choice(len(cur_mat), size=n, replace=False)
    x_all = np.vstack([ref_mat[idx_r], cur_mat[idx_c]])
    y_all = np.concatenate([np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.int32)])
    x_tr, x_te, y_tr, y_te = train_test_split(x_all, y_all, test_size=0.3, random_state=seed, stratify=y_all)
    clf = HistGradientBoostingClassifier(max_iter=60, max_depth=5, random_state=seed)
    clf.fit(x_tr, y_tr)
    probs = clf.predict_proba(x_te)[:, 1]
    return round(float(roc_auc_score(y_te, probs)), 4)


def run_drift_analysis(
    ref_df: pl.DataFrame,
    cur_df: pl.DataFrame,
    columns: list[str],
    reference_label: str = "2024-01",
    current_label: str = "2024-06",
    psi_threshold: float = 0.10,
    auc_threshold: float = 0.62,
    figures_dir: Path | None = None,
) -> DriftReport:
    """Run univariate (KS, PSI, Wasserstein) + multivariate (Domain Classifier) drift analysis."""
    metrics_list: list[FeatureDriftMetrics] = []
    for col in columns:
        r_vals = ref_df[col].drop_nulls().to_numpy().astype(np.float64)
        c_vals = cur_df[col].drop_nulls().to_numpy().astype(np.float64)
        ks_res = ks_2samp(r_vals, c_vals)
        psi_val = compute_psi(r_vals, c_vals)
        wass = float(wasserstein_distance(r_vals, c_vals))
        drifted = bool(psi_val >= psi_threshold)
        metrics_list.append(
            FeatureDriftMetrics(
                feature=col,
                ks_stat=round(float(ks_res.statistic), 4),
                ks_p_value=round(float(ks_res.pvalue), 6),
                psi=round(psi_val, 4),
                wasserstein=round(wass, 4),
                ref_mean=round(float(r_vals.mean()), 3),
                cur_mean=round(float(c_vals.mean()), 3),
                drifted=drifted,
            )
        )

    ref_mat = ref_df.select(columns).fill_null(0.0).to_numpy().astype(np.float32)
    cur_mat = cur_df.select(columns).fill_null(0.0).to_numpy().astype(np.float32)
    dom_auc = compute_domain_classifier_auc(ref_mat, cur_mat)
    n_drifted = sum(1 for m in metrics_list if m.drifted)
    overall = bool((n_drifted >= 2) or (dom_auc >= auc_threshold))

    report = DriftReport(
        reference_label=reference_label,
        current_label=current_label,
        n_reference=ref_df.height,
        n_current=cur_df.height,
        features=metrics_list,
        n_drifted_features=n_drifted,
        domain_classifier_auc=dom_auc,
        overall_drift_detected=overall,
    )

    if figures_dir is not None:
        _plot_drift(report, ref_df, cur_df, figures_dir / "v08_drift_diagnostics.png")

    logger.info(
        "Drift Audit ({} vs {}) | drifted_features={}/{} | DomainClf AUC={:.4f} | DRIFT={}",
        reference_label,
        current_label,
        n_drifted,
        len(columns),
        dom_auc,
        overall,
    )
    return report


def save_drift_json(report: DriftReport, out_path: Path) -> Path:
    """Persist drift audit report as JSON (consumed by Closed-Loop Trigger & AI Drift Copilot)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return out_path


def _plot_drift(
    report: DriftReport,
    ref_df: pl.DataFrame,
    cur_df: pl.DataFrame,
    out_path: Path,
) -> None:
    """Render 2-panel PSI bar chart and ETA distribution shift overlay."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=140)

    feats = [f.feature for f in report.features]
    psis = [f.psi for f in report.features]
    colors = ["#dc2626" if p >= 0.25 else "#f59e0b" if p >= 0.10 else "#16a34a" for p in psis]
    ax1.barh(feats[::-1], psis[::-1], color=colors[::-1], alpha=0.88)
    ax1.axvline(0.10, color="#f59e0b", ls="--", label="Moderate Shift (0.10)")
    ax1.axvline(0.25, color="#dc2626", ls="--", label="Critical Drift (0.25)")
    ax1.set_title(
        f"Feature PSI ({report.reference_label} vs {report.current_label}) | "
        f"Domain Clf AUC={report.domain_classifier_auc:.3f}",
        fontweight="bold",
    )
    ax1.set_xlabel("Population Stability Index (PSI)")
    ax1.legend(fontsize=8)
    ax1.grid(axis="x", ls="--", alpha=0.4)

    target_col = "duration_min" if "duration_min" in ref_df.columns else report.features[0].feature
    r_samp = np.clip(ref_df[target_col].to_numpy()[:50_000], 0, 60)
    c_samp = np.clip(cur_df[target_col].to_numpy()[:50_000], 0, 60)
    ax2.hist(
        r_samp, bins=40, density=True, alpha=0.55, color="#2563eb", label=f"Ref ({report.reference_label})"
    )
    ax2.hist(
        c_samp, bins=40, density=True, alpha=0.55, color="#dc2626", label=f"Cur ({report.current_label})"
    )
    ax2.set_title(f"Distribution Shift Overlay: {target_col}", fontweight="bold")
    ax2.set_xlabel(target_col)
    ax2.set_ylabel("Density")
    ax2.legend()
    ax2.grid(axis="y", ls="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
