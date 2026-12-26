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
3. Один раз за семестр підключіть цей репозиторій як джерело стартового коду:
   ```bash
   git remote add course https://github.com/MrTomkaYurii/cloudpulse-ml-starter.git
   ```

## Одна лабораторна робота = одна гілка

| | Гілка | Хто змінює |
|---|---|---|
| Стартовий код роботи NN | `course/starter/lab-NN` | викладач |
| Ваш розв'язок роботи NN | `lab-NN` у вашому репозиторії | ви |
| Здана версія | тег `v0.N` (для ЛР 10 — `v1.0`) | ви |

Кожну роботу починайте з її стартової гілки, наприклад ЛР 5:
```bash
git fetch course
git checkout -b lab-05 course/starter/lab-05
uv sync
```
ЛР 1 починають з власної `main`: `git checkout -b lab-01`.

Стартова гілка вже містить готові розв'язки попередніх робіт, тому помилка в минулій лабораторній не завадить наступній. Зливати `lab-NN` між собою не потрібно.

Реалізуйте всі `# TODO` за файлом `ЛРNN_Практична` (NN — номер роботи), виконайте завдання з теки `practice/lab-NN/` і здайте:
```bash
git push origin lab-05
git tag -a v0.5 -m "Lab 5"
git push origin v0.5
```

## Карта стартових гілок

| Гілка | Версія | Тема лабораторної роботи |
|---|---|---|
| `starter/lab-01` (`main`) | `v0.1` | GitHub Codespaces, модульний ML-пакет, Time-Based CV + SLA |
| `starter/lab-02` | `v0.2` | Polars/DuckDB, DVC + DagsHub S3, Pandera DLQ, Point-in-Time ознаки |
| `starter/lab-03` | `v0.3` | MLflow 3 (`skops`), Optuna NSGA-II Pareto, Split Conformal Prediction |
| `starter/lab-04` | `v0.4` | CT DAG, 4-Gate Promotion Gate, Neon PostgreSQL UPSERT |
| `starter/lab-05` | `v0.5` | ONNX Runtime (22×), FastAPI Online Serving, Multi-Stage Docker, Locust |
| `starter/lab-06` | `v0.6` | Деплой на Render (Docker), Shadow/Canary Sticky Router, SRM `/ab-report` |
| `starter/lab-07` | `v0.7` | Піраміда ML-тестування (CheckList + Fuzzing), GitHub Actions CI/CD + Trivy |
| `starter/lab-08` | `v0.8` | Prometheus + Grafana Cloud, PSI & Domain Classifier Drift, Hysteresis Auto-Retrain |
| `starter/lab-09` | `v0.9` | Real-Time TreeSHAP (`POST /explain`), Slice Fairness Audit, LLMOps Guardrails |
| `starter/lab-10` | `v1.0` | Terraform IaC, FinOps TCO-аналіз, Model Card, Runbook, ML Test Score 28/28 |

## Код лекцій

Приклади з лекцій лежать у цьому самому репозиторії, у гілках `lec-01` … `lec-10`. Це окремий навчальний проєкт BikePulse, у лабораторні його код не переносять. Зручно тримати його в окремій теці:
```bash
git clone -b lec-01 https://github.com/MrTomkaYurii/cloudpulse-ml-starter.git bikepulse
```
