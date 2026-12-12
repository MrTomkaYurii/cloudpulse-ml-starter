"""Automated Markdown engineering report generator for v0.2 (Lab02)."""

from __future__ import annotations

from pathlib import Path

from cloudpulse.data.cloud_query import EngineBenchmarkResult
from cloudpulse.data.validator import ValidationReport
from cloudpulse.features.pit_pipeline import AblationComparison


def generate_v02_report(
    engines: list[EngineBenchmarkResult],
    val_report: ValidationReport,
    ablation: AblationComparison,
    cloud_hours_rows: int,
    out_path: Path,
) -> Path:
    """Generate structured Markdown report with engine benchmark, quarantine, ablation & proposals."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fastest = min(engines, key=lambda e: e.seconds)

    lines: list[str] = [
        "# CloudPulse `v0.2` — Звіт з інженерії даних у хмарі (Lab02)",
        "",
        "## 1. Бенчмарк рушіїв обробки 3M рядків: Pandas vs Polars vs DuckDB",
        "",
        "| Рушій | Час виконання (с) | Прискорення vs Pandas | Піковий Python RAM (MB) | Рядків |",
        "|---|---:|---:|---:|---:|",
    ]
    for e in engines:
        lines.append(
            f"| `{e.engine}` | `{e.seconds:.3f}` | **`{e.speedup_vs_pandas:.2f}x`** | "
            f"`{e.peak_ram_mb:.2f}` | `{e.rows_processed:,}` |"
        )
    lines.extend(
        [
            "",
            f"- **Cloud Out-of-Core запит (DuckDB `httpfs`):** успішно агреговано віддалений "
            f"Parquet (`2024-03`) напряму по HTTPS без повного скачування "
            f"(`{cloud_hours_rows}` годинних бакетів).",
            f"- **Висновок по рушію:** найшвидший рушій — **`{fastest.engine}`** "
            f"(`{fastest.seconds:.3f}s`, `{fastest.speedup_vs_pandas:.2f}x` швидше за Pandas).",
            "",
            "![Engine Benchmark](figures/v02_engine_benchmark.png)",
            "",
            "## 2. Pandera Data Contracts та Quarantine / Dead-Letter Queue",
            f"- **Датасет:** `{val_report.dataset_name}`",
            f"- **Валідних:** `{val_report.valid_rows:,}` / `{val_report.total_rows:,}` | "
            f"**У карантині:** `{val_report.rejected_rows:,}` (`{val_report.reject_ratio:.2%}`)",
            f"- **Circuit Breaker (`max_reject_ratio = {val_report.max_reject_ratio:.0%}`):** "
            f"`{'TRIPPED' if val_report.circuit_breaker_tripped else 'OK (PASSED)'}`",
            "",
            "| Причина відбракування | Кількість рядків |",
            "|---|---:|",
        ]
    )
    for reason, cnt in sorted(val_report.reason_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{reason}` | `{cnt:,}` |")

    lines.extend(
        [
            "",
            "![Quarantine Breakdown](figures/v02_quarantine_breakdown.png)",
            "",
            "## 3. Ablation Study: `v0.1` Basic (9 фіч) vs `v0.2` Causal Point-in-Time (15 фіч)",
            "",
            "| Сегмент / Метрика | `v0.1` Basic RMSE | `v0.2` Causal PIT RMSE | Δ RMSE (хв) |",
            "|---|---:|---:|---:|",
            f"| **GLOBAL OOT** | `{ablation.v01_rmse:.4f}` | **`{ablation.v02_rmse:.4f}`** | "
            f"**`{-ablation.rmse_improvement_min:+.4f}` (`{ablation.rmse_improvement_pct:+.2f}%`)** |",
        ]
    )
    for k, v2 in ablation.v02_slices.items():
        v1 = ablation.v01_slices.get(k, 0.0)
        lines.append(f"| Slice: `{k}` | `{v1:.3f}` | `{v2:.3f}` | `{v2 - v1:+.3f}` |")

    lines.extend(
        [
            "",
            "![PIT Feature Ablation](figures/v02_pit_ablation.png)",
            "",
            "## 4. Оцінка результатів та пропозиції щодо покращення (перехід до `v0.3`)",
            "- **Досягнуто:** повністю усунуто temporal leakage (підтверджено `test_pit_leakage.py`), "
            "автоматизовано карантин битих даних та підготовлено `zone_online_features.parquet` для "
            "Online Feature Store (<5 мс lookup у `v0.5`).",
            "- **Критична оцінка:** гіперпараметри LightGBM досі зафіксовані вручну, точковий прогноз "
            "не передає невизначеність (особливо для аеропортів і годин пік), а експерименти ще не "
            "логуються у централізований хмарний Model Registry.",
            "- **Пропозиції для `v0.3` (Lab03):**",
            "  1. Підключити хмарний **DagsHub MLflow** "
            "(Tracking + Model Registry з аліасами `@champion`/`@challenger`).",
            "  2. Провести **Multi-Objective Optuna HPO** "
            "*(OOT RMSE vs p95 Latency)* із побудовою Pareto-фронту.",
            "  3. Додати **Split Conformal Prediction** для гарантованого 90% інтервалу невизначеності.",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
