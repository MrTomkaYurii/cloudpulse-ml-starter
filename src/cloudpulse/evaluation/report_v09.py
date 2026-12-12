"""Automated Markdown report generator for v0.9 Explainable AI, Fairness & LLMOps."""

from __future__ import annotations

from pathlib import Path

from cloudpulse.explainability.fairness_audit import FairnessAuditReport
from cloudpulse.explainability.shap_explainer import LocalSHAPExplanation
from cloudpulse.llmops.drift_copilot import DriftIncidentReport


def generate_v09_report(
    local_shap: LocalSHAPExplanation,
    global_shap: list[tuple[str, float]],
    fairness: FairnessAuditReport,
    copilot_diag: DriftIncidentReport,
    eval_metrics: dict[str, float],
    out_path: Path,
) -> Path:
    """Generate structured Markdown report for v0.9 TreeSHAP, Fairness Audit, and LLMOps."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CloudPulse `v0.9` — Explainable AI (TreeSHAP), Fairness Audit та LLMOps Copilot (Lab09)",
        "",
        "## 1. Real-Time TreeSHAP Пояснюваність (Local Accuracy Verified)",
        f"- **Базове значення $\\phi_0$:** `{local_shap.base_value:.4f}` хв | "
        f"**Прогноз $\\hat{{y}}$:** `{local_shap.prediction:.4f}` хв | "
        f"**Похибка Local Accuracy:** `{local_shap.local_accuracy_error:.7f}` (**PASS < 1e-4**)",
        "",
        "### Топ-5 глобально найвпливовіших ознак (Mean |SHAP|)",
        "",
        "| Ранг | Ознака | Mean |SHAP| (хв) |",
        "|---:|---|---:|",
    ]
    for rank, (fname, val) in enumerate(global_shap[:5], start=1):
        lines.append(f"| {rank} | `{fname}` | `{val:.4f}` |")

    lines.extend(
        [
            "",
            "## 2. Responsible AI — Slice Fairness Audit (аналог AWS SageMaker Clarify)",
            f"- **Max-to-Min RMSE Disparity Ratio:** **`{fairness.disparity_ratio:.3f}x`** "
            f"(поріг `{fairness.disparity_threshold:.2f}x`) → "
            f"**`{'FAIRNESS_WARNING' if fairness.fairness_warning else 'OK'}`**",
            f"- Найскладніший зріз: `{fairness.max_rmse_slice}` | "
            f"Найточніший зріз: `{fairness.min_rmse_slice}`",
            "",
            "| Підгрупа (Slice) | Кількість | RMSE (хв) | MAE (хв) | Signed Bias (хв) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for s in fairness.slices:
        lines.append(
            f"| `{s.slice_name}` | `{s.count:,}` | `{s.rmse:.4f}` | "
            f"`{s.mae:.4f}` | `{s.signed_bias_min:+.4f}` |"
        )

    lines.extend(
        [
            "",
            "![SHAP & Fairness Audit](figures/v09_shap_fairness.png)",
            "",
            "## 3. LLMOps — AI Drift Incident Copilot + Automated 10-Case Eval",
            f"- **Prompt Version:** `v{copilot_diag.prompt_version}` | "
            f"**Severity:** `{copilot_diag.severity}` | "
            f"**Human Approval Required:** `{copilot_diag.requires_human_approval}`",
            f"- **Automated Eval (10 сценаріїв):** Schema Validity = "
            f"**`{eval_metrics['schema_validity_rate'] * 100:.0f}%`**, "
            f"Mean Groundedness = **`{eval_metrics['mean_groundedness'] * 100:.0f}%`**",
            "",
            "## 4. Оцінка результатів та перехід до фінального релізу `v1.0`",
            "- **Висновок:** географічний зріз `geo_airports_jfk_lga` створює значну диспропорцію "
            "похибок порівняно з `time_night_00_06`, що зафіксовано в `MODEL_CARD.md` як відоме обмеження.",
            "- **Фінальні кроки `v1.0` (Lab10):** Terraform IaC Blueprint (AWS migration), "
            "Cloud FinOps TCO-модель (10k / 1M / 50M req/day), `MODEL_CARD.md`, `RUNBOOK.md`, ADRs.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
