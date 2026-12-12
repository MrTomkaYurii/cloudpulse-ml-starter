"""Automated Markdown engineering report generator for v0.3 (Lab03)."""

from __future__ import annotations

from pathlib import Path

from cloudpulse.evaluation.conformal import ConformalCalibration
from cloudpulse.models.hpo import MultiObjectiveHPOResult
from cloudpulse.models.registry import RegisteredVersionInfo


def generate_v03_report(
    hpo: MultiObjectiveHPOResult,
    conformal_curve: list[ConformalCalibration],
    champ_oot_rmse: float,
    chall_oot_rmse: float,
    champ_reg: RegisteredVersionInfo,
    chall_reg: RegisteredVersionInfo,
    sla_ms: float,
    out_path: Path,
) -> Path:
    """Generate structured Markdown report for v0.3 HPO, Conformal Prediction, and Registry."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    c90 = next((c for c in conformal_curve if abs(c.alpha - 0.10) < 1e-6), conformal_curve[0])

    lines: list[str] = [
        "# CloudPulse `v0.3` — Multi-Objective HPO, Conformal Prediction та Model Registry (Lab03)",
        "",
        "## 1. Multi-Objective Optuna HPO (NSGA-II): Pareto-фронт (Accuracy vs Latency)",
        f"- **Усього тріалів:** `{len(hpo.all_trials)}` | "
        f"**На Pareto-фронті:** `{len(hpo.pareto_trials)}` | **SLA:** `p95 <= {sla_ms:.0f} ms`",
        f"- **Обраний `@champion`:** Trial `#{hpo.champion.trial_number}` → "
        f"Val RMSE = `{hpo.champion.val_rmse:.4f}` хв, "
        f"Blind OOT (`2024-03`) RMSE = **`{champ_oot_rmse:.4f}`** хв, "
        f"Single P95 = **`{hpo.champion.p95_latency_ms:.3f} ms`**",
        f"- **Обраний `@challenger`:** Trial `#{hpo.challenger.trial_number}` → "
        f"Val RMSE = `{hpo.challenger.val_rmse:.4f}` хв, "
        f"Blind OOT (`2024-03`) RMSE = `{chall_oot_rmse:.4f}` хв, "
        f"Single P95 = `{hpo.challenger.p95_latency_ms:.3f} ms`",
        "",
        "| Trial | Val RMSE (хв) | P95 Latency (ms) | Pareto? | n_estimators | num_leaves | learning_rate |",
        "|---:|---:|---:|:---:|---:|---:|---:|",
    ]
    for t in sorted(hpo.pareto_trials, key=lambda x: x.val_rmse):
        lines.append(
            f"| `#{t.trial_number}` | `{t.val_rmse:.4f}` | `{t.p95_latency_ms:.3f}` | "
            f"**YES** | `{t.params.get('n_estimators')}` | `{t.params.get('num_leaves')}` | "
            f"`{t.params.get('learning_rate', 0.0):.4f}` |"
        )

    lines.extend(
        [
            "",
            "![Pareto Front](figures/v03_pareto_front.png)",
            "",
            "## 2. Split Conformal Prediction — Гарантовані інтервали невизначеності (Blind OOT `2024-03`)",
            "",
            "| Рівень довіри ($1-\\alpha$) | Калібрувальний квантиль $\\hat{q}$ (хв) | "
            "Емпіричне OOT покриття | Середня ширина інтервалу (хв) |",
            "|---:|---:|---:|---:|",
        ]
    )
    for c in conformal_curve:
        lines.append(
            f"| `{c.target_coverage * 100:.0f}%` | `±{c.quantile_q:.3f}` | "
            f"**`{c.empirical_coverage * 100:.2f}%`** | `{c.avg_interval_width_min:.2f}` |"
        )

    lines.extend(["", "### Покриття 90% інтервалу по операційних зрізах (`2024-03`)", ""])
    lines.append("| Операційний зріз | Емпіричне покриття (Target 90%) |")
    lines.append("|---|---:|")
    for k, v in c90.slice_coverage.items():
        lines.append(f"| `{k}` | `{v * 100:.2f}%` |")

    lines.extend(
        [
            "",
            "![Conformal Calibration](figures/v03_conformal_calibration.png)",
            "",
            "## 3. MLflow Model Registry (Lineage & Aliases)",
            "",
            "| Alias | Model Name | Registry Version | MLflow Run ID |",
            "|---|---|---:|---|",
            f"| `@champion` | `{champ_reg.model_name}` | `v{champ_reg.version}` | `{champ_reg.run_id}` |",
            f"| `@challenger` | `{chall_reg.model_name}` | `v{chall_reg.version}` | `{chall_reg.run_id}` |",
            "",
            "## 4. Оцінка результатів та пропозиції щодо покращення (перехід до `v0.4`)",
            "- **Еволюція якості:** `v0.1` Basic (`5.34` хв) → `v0.2` Causal PIT (`5.17` хв) → "
            f"`v0.3` Pareto-оптимізований `@champion` (**`{champ_oot_rmse:.4f}` хв** на сліпому `2024-03` "
            f"+ 90% Conformal інтервал `±{c90.quantile_q:.2f}` хв).",
            "- **Критична оцінка:** глобальне Conformal покриття близьке до цільових 90%, але на "
            "сегменті аеропортів (`airport_jfk_lga`) гетероскедастичність знижує локальне покриття "
            "(напрям для Conformalized Quantile Regression у майбутньому). Також запуск навчання й "
            "переключення `@champion` досі відбувається вручну без автоматичного статистичного гейту.",
            "- **Пропозиції для `v0.4` (Lab04):**",
            "  1. Обгорнути весь цикл у відмовостійкий DAG (**Prefect**) з кешуванням та ретраями.",
            "  2. Додати **статистичний Promotion Gate** "
            "(Paired Bootstrap Test + Slice Guardrails + Conformal Gate).",
            "  3. Додати крок матеріалізації `zone_online_features` у хмарний **Neon PostgreSQL**.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
