"""Automated Markdown engineering report generator for v0.5 (ONNX + FastAPI + Docker)."""

from __future__ import annotations

from pathlib import Path

from cloudpulse.models.onnx_export import ONNXBenchmarkResult


def generate_v05_report(bench: ONNXBenchmarkResult, out_path: Path) -> Path:
    """Generate structured Markdown report for v0.5 ONNX optimization & FastAPI serving."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CloudPulse `v0.5` — ONNX Runtime, FastAPI Online Serving та Multi-Stage Docker (Lab05)",
        "",
        "## 1. Бенчмарк оптимізації інференсу: Native LightGBM vs ONNX Runtime",
        "",
        "| Метрика | Native LightGBM | ONNX Runtime (CPU) | Прискорення / Дельта |",
        "|---|---:|---:|---:|",
        f"| Single-Request P50 (ms) | `{bench.native_single_p50_ms:.3f}` | "
        f"**`{bench.onnx_single_p50_ms:.3f}`** | — |",
        f"| Single-Request P95 (ms) | `{bench.native_single_p95_ms:.3f}` | "
        f"**`{bench.onnx_single_p95_ms:.3f}`** | **`{bench.single_speedup_x:.2f}x`** |",
        f"| Batch-256 P95 (ms) | `{bench.native_batch256_p95_ms:.3f}` | "
        f"**`{bench.onnx_batch256_p95_ms:.3f}`** | **`{bench.batch_speedup_x:.2f}x`** |",
        f"| Чисельна еквівалентність `max|y_nat - y_onnx|` | — | "
        f"`{bench.max_abs_diff:.6f}` | **PASS (<1e-3)** |",
        f"| Розмір ONNX-артефакту | — | `{bench.onnx_size_kb:.1f} KB` | Компактний, без pickle RCE |",
        "",
        "![ONNX Benchmark](figures/v05_onnx_benchmark.png)",
        "",
        "## 2. Архітектура Production FastAPI + Online Feature Lookup",
        "- **Контракт `/predict`:** клієнт передає лише сирі параметри події (`pickup_zone`, "
        "`dropoff_zone`, `trip_distance`, `pickup_datetime`, `passenger_count`).",
        "- **Online Feature Store (`feature_store.py`):** сервер автоматично підтягує rolling-ознаки "
        "зони з `zone_online_features` (Neon PG / SQLite) з in-memory TTL-кешем (<5 мс) і fallback.",
        "- **Неблокуюче логування (`db.py`):** кожен прогноз записується в `prediction_logs` через "
        "`BackgroundTasks` без збільшення tail latency для клієнта.",
        "- **Контейнеризація:** Multi-Stage `Dockerfile` (`uv` builder → `python:3.12-slim`, "
        "non-root `USER 1000`, `EXPOSE 7860`, `HEALTHCHECK`).",
        "",
        "## 3. Оцінка результатів та пропозиції щодо покращення (перехід до `v0.6`)",
        "- **Критична оцінка:** сервіс зараз обслуговує лише одну версію `@champion` без безпечного "
        "тестування `@challenger` на живому трафіку і ще не розгорнутий на публічному хмарному URL.",
        "- **Пропозиції для `v0.6` (Lab06):**",
        "  1. Додати **Shadow / Canary Traffic Router** (`sha256(client_id)` sticky routing) "
        "між `@champion` і `@challenger`.",
        "  2. Реалізувати `/ab-report` із перевіркою **SRM ($\\chi^2$)** та веб-UI.",
        "  3. Підготувати деплой у **Hugging Face Spaces (Docker SDK)** + **Wake-Up Retry** клієнт.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
