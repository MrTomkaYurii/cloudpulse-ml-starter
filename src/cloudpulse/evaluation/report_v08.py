"""Automated Markdown report generator for v0.8 Observability, Drift & Closed-Loop Retraining."""

from __future__ import annotations

from pathlib import Path

from cloudpulse.monitoring.drift import DriftReport
from cloudpulse.monitoring.retrain_trigger import RetrainTriggerDecision


def generate_v08_report(
    report: DriftReport,
    first_trigger: RetrainTriggerDecision,
    second_trigger: RetrainTriggerDecision,
    out_path: Path,
) -> Path:
    """Generate structured Markdown report for v0.8 drift detection & Closed-Loop safety rails."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CloudPulse `v0.8` — Observability, Детекція Дрейфу та Closed-Loop Auto-Retraining (Lab08)",
        "",
        f"## 1. Аудит реального сезонного дрейфу (`{report.reference_label}` vs `{report.current_label}`)",
        f"- **Multivariate Domain Classifier ROC-AUC:** **`{report.domain_classifier_auc:.4f}`** "
        f"(`> 0.62` = статистично виявлений багатовимірний зсув)",
        f"- **Ознак із дрейфом (PSI ≥ 0.10):** `{report.n_drifted_features}` / `{len(report.features)}`",
        "",
        "| Ознака / Таргет | Ref Mean | Cur Mean | KS Stat | KS $p$-value | PSI | Wasserstein | Дрейф? |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for f in report.features:
        lines.append(
            f"| `{f.feature}` | `{f.ref_mean:.3f}` | `{f.cur_mean:.3f}` | "
            f"`{f.ks_stat:.4f}` | `{f.ks_p_value:.6f}` | **`{f.psi:.4f}`** | "
            f"`{f.wasserstein:.4f}` | `{'YES' if f.drifted else 'no'}` |"
        )

    lines.extend(
        [
            "",
            "![Drift Diagnostics](figures/v08_drift_diagnostics.png)",
            "",
            "## 2. Closed-Loop Auto-Retraining із запобіжниками (Hysteresis + Cooldown)",
            f"- **1-й запуск тригера:** `should_retrain={first_trigger.should_retrain}` — "
            f"{first_trigger.reason}",
            f"- **2-й негайний запуск (перевірка Cooldown 24h):** "
            f"`should_retrain={second_trigger.should_retrain}`, "
            f"`cooldown_blocked={second_trigger.cooldown_blocked}` — {second_trigger.reason}",
            "",
            "## 3. Оцінка результатів та пропозиції для `v0.9`",
            "- **Спостереження про KS-test на великих вибірках:** при $N=100,000$ майже всі $p$-value "
            "KS-тесту дорівнюють `0.000000`, навіть коли PSI < 0.05 — це практично доводить, чому "
            "для production-алертів використовують **PSI + Wasserstein + Domain Classifier**, а не сам KS!",
            "- **Пропозиції для `v0.9` (Lab09):**",
            "  1. Додати реальний **TreeSHAP (`/explain`)** для пояснення кожного прогнозу в реальному часі.",
            "  2. Провести **Slice Fairness Audit** (диспропорція похибок по гео-зонах і годинах).",
            "  3. Інтегрувати **AI Drift Incident Copilot** (LLMOps + Guardrails + Evals), який "
            "читає `drift_report.json` і формує структурований діагноз інциденту.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
