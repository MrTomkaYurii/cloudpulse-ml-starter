"""Automated Markdown report generator for v0.4 Continuous Training & Promotion Gate."""

from __future__ import annotations

from pathlib import Path

from cloudpulse.pipelines.ct_pipeline import CTRunResult


def generate_v04_report(
    reject_run: CTRunResult,
    approve_run: CTRunResult,
    out_path: Path,
) -> Path:
    """Generate structured Markdown report comparing REJECT vs APPROVE CT pipeline runs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# CloudPulse `v0.4` — Continuous Training DAG та Statistical Promotion Gate (Lab04)",
        "",
        "## 1. Порівняння двох реальних прогонів CT-пайплайну (Reject vs Approve)",
        "",
        "| Параметр / Гейт | Прогін А (Слабкий Challenger) | Прогін Б (Сильний Challenger) |",
        "|---|---|---|",
        f"| **Вердикт гейту** | **`{'APPROVED' if reject_run.decision.approved else 'REJECTED'}`** | "
        f"**`{'APPROVED' if approve_run.decision.approved else 'REJECTED'}`** |",
        f"| Champion OOT RMSE | `{reject_run.decision.champion_rmse:.4f}` хв | "
        f"`{approve_run.decision.champion_rmse:.4f}` хв |",
        f"| Challenger OOT RMSE | `{reject_run.decision.challenger_rmse:.4f}` хв | "
        f"`{approve_run.decision.challenger_rmse:.4f}` хв |",
        f"| Покращення (%) | `{reject_run.decision.improvement_pct:+.2f}%` | "
        f"**`{approve_run.decision.improvement_pct:+.2f}%`** |",
        f"| Paired Bootstrap $p$-value | `{reject_run.decision.p_value:.4f}` | "
        f"**`{approve_run.decision.p_value:.4f}`** |",
        f"| Найгірший зріз (деградація) | `{reject_run.decision.worst_slice_name}` "
        f"(`{reject_run.decision.worst_slice_degradation_pct:+.2f}%`) | "
        f"`{approve_run.decision.worst_slice_name}` "
        f"(`{approve_run.decision.worst_slice_degradation_pct:+.2f}%`) |",
        f"| Conformal 90% Coverage | `{reject_run.decision.conformal_coverage * 100:.2f}%` | "
        f"`{approve_run.decision.conformal_coverage * 100:.2f}%` |",
        f"| Challenger P95 Latency | `{reject_run.decision.challenger_p95_ms:.2f} ms` | "
        f"`{approve_run.decision.challenger_p95_ms:.2f} ms` |",
        f"| Новий `@champion` / `@rollback` | `None` / `unchanged` | "
        f"`v{approve_run.promoted_version}` / `v{approve_run.rollback_version}` |",
        f"| Online Features Upserted | `{reject_run.online_features_upserted}` зон | "
        f"`{approve_run.online_features_upserted}` зон |",
        "",
        "![Promotion Gate — Approved Run](figures/v04_promotion_gate_approved.png)",
        "",
        "![Promotion Gate — Rejected Run](figures/v04_promotion_gate_rejected.png)",
        "",
        "## 2. Телеметрія кроків DAG (Прогін Б)",
        "",
        "| Крок DAG | Статус | Спроби | Час (с) |",
        "|---|---|---:|---:|",
    ]
    for st in approve_run.steps:
        lines.append(f"| `{st.step_name}` | `{st.status}` | `{st.attempts}` | `{st.seconds:.3f}` |")

    lines.extend(
        [
            "",
            "## 3. Оцінка результатів та пропозиції щодо покращення (перехід до `v0.5`)",
            "- **Досягнуто:** повністю автоматизовано 6-кроковий CT-пайплайн із ретраями, "
            "ідемпотентною матеріалізацією `zone_online_features` у БД (Neon PG / SQLite) та "
            "4-критеріальним статистичним гейтом з автоматичним збереженням `@rollback`.",
            "- **Критична оцінка:** модель досі виконується у нативному Python/LightGBM (немає "
            "оптимізованого ONNX Runtime) та ще не обгорнута в Production REST API / Docker.",
            "- **Пропозиції для `v0.5` (Lab05):**",
            "  1. Експортувати `@champion` в **ONNX Runtime** та провести бенчмарк прискорення.",
            "  2. Розробити **FastAPI** сервіс із **Online Feature Lookup (<5 мс)** "
            "із `zone_online_features` та асинхронним логуванням у `prediction_logs`.",
            "  3. Зібрати **Multi-Stage Docker** (<400 MB, non-root) і перевірити p95 SLA під навантаженням.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
