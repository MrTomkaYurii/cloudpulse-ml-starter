# CloudPulse ML Platform — Student Starter Repository (2026–2027)

Навчальний стартовий репозиторій до курсу **«Інженерія машинного навчання у хмарних середовищах» (ВК-03, ЧНУ)** — 10 послідовних лабораторних робіт (`v0.1` → `v1.0`) на безкоштовному (`$0`) хмарному стеку.

## Як почати роботу (1 спільний репозиторій на весь семестр)

1. Натисніть зелену кнопку **«Use this template» → «Create a new repository»** у GitHub (створіть свій приватний репозиторій `cloudpulse-ml-<прізвище>`).
2. Відкрийте свій репозиторій у **GitHub Codespaces** (або клонуйте локально):
   ```bash
   git clone https://github.com/<ваш-логін>/cloudpulse-ml-<прізвище>.git
   cd cloudpulse-ml-<прізвище>
   uv sync --all-extras
   ```
3. **Робота по гілках (1 лаба = 1 гілка + тег `v0.X`):**
   - **ЛР №1:** ви вже на гілці `main` (= `starter/lab-01`). Створіть робочу гілку:
     ```bash
     git checkout -b lab-01
     ```
   - Реалізуйте всі `# TODO` згідно з `INSTRUCTION.docx`, переконайтеся що `ruff`, `mypy` та `pytest` зелені, злийте PR у свій `main` і поставте тег:
     ```bash
     git tag -a v0.1 -m "Release v0.1"
     git push origin main --tags
     ```
   - **ЛР №2–№10:** продовжуйте від власного `main` (`git checkout -b lab-02`) **або**, якщо ви пропустили попередню лабу, переключіться на чистий стартовий каркас відповідної лаби:
     ```bash
     git checkout -b lab-05 origin/starter/lab-05
     ```

## Карта стартових гілок

| Гілка | Версія | Тема лабораторної роботи |
|---|---|---|
| `starter/lab-01` (`main`) | `v0.1` | GitHub Codespaces, модульний ML-пакет, Time-Based CV + SLA |
| `starter/lab-02` | `v0.2` | Polars/DuckDB, DVC + DagsHub S3, Pandera DLQ, Point-in-Time ознаки |
| `starter/lab-03` | `v0.3` | MLflow 3 (`skops`), Optuna NSGA-II Pareto, Split Conformal Prediction |
| `starter/lab-04` | `v0.4` | Prefect Cloud CT DAG, 4-Gate Promotion Gate, Neon PostgreSQL UPSERT |
| `starter/lab-05` | `v0.5` | ONNX Runtime (22×), FastAPI Online Serving, Multi-Stage Docker, Locust |
| `starter/lab-06` | `v0.6` | Hugging Face Spaces Deploy, Shadow/Canary Sticky Router, SRM `/ab-report` |
| `starter/lab-07` | `v0.7` | Піраміда ML-тестування (CheckList + Fuzzing), GitHub Actions CI/CD + Trivy |
| `starter/lab-08` | `v0.8` | Prometheus + Grafana Cloud, PSI & Domain Classifier Drift, Hysteresis Auto-Retrain |
| `starter/lab-09` | `v0.9` | Real-Time TreeSHAP (`POST /explain`), Slice Fairness Audit, LLMOps Guardrails |
| `starter/lab-10` | `v1.0` | Terraform IaC, FinOps TCO-аналіз, Model Card, Runbook, ML Test Score 28/28 |
