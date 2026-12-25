# BikePulse — Лекційний Live-Coding репозиторій (ВК-03, ЧНУ, 2026–2027)

Наскрізний навчальний проєкт для демонстрації на лекціях курсу **«Інженерія машинного навчання у хмарних середовищах»**.
На відміну від лабораторного репозиторію (`cloudpulse-ml-starter` на даних NYC TLC), тут використовується паралельний компактний домен **BikePulse (прогноз тривалості та попиту міського велопрокату)** — кожна лекція запускається на проєкторі за **5–10 секунд** без спойлерів до лабораторних `# TODO`!

## Карта лекційних гілок (`lec-01` → `lec-10`)

| Гілка | Тема лекції | Live-Demo скрипт | Jupyter Notebook |
|---|---|---|---|
| `lec-01` | CRISP-ML(Q), антипатерн ноутбука, `src/` пакет, Pydantic, Time-Based CV + Bootstrap CI | `demos/lec01_antipattern_vs_clean.py` | `notebooks/lec01_walkthrough.ipynb` |
| `lec-02` | Polars vs Pandas, Data Contracts + Quarantine DLQ, Point-in-Time `shift(1)` + Bayesian | `demos/lec02_pit_and_dlq.py` | `notebooks/lec02_walkthrough.ipynb` |
| `lec-03` | Multi-Objective Pareto (MAE vs Latency), Split Conformal Prediction, `skops` | `demos/lec03_pareto_conformal.py` | `notebooks/lec03_walkthrough.ipynb` |
| `lec-04` | CT Pipeline, 4-Gate Promotion Gate (Paired Bootstrap + Simpson's Paradox), UPSERT | `demos/lec04_promotion_gate.py` | `notebooks/lec04_walkthrough.ipynb` |
| `lec-05` | Model Optimization, FastAPI Serving, TTL Cache, Little's Law Bottleneck | `demos/lec05_serving_littles_law.py` | `notebooks/lec05_walkthrough.ipynb` |
| `lec-06` | SHA-256 Sticky Router, Shadow Fault Isolation, Canary SRM chi-square | `demos/lec06_shadow_canary_srm.py` | `notebooks/lec06_walkthrough.ipynb` |
| `lec-07` | ML Testing Pyramid: CheckList (MFT/INV/DIR) + Security Input Fuzzing | `demos/lec07_checklist_fuzzing.py` | `notebooks/lec07_walkthrough.ipynb` |
| `lec-08` | Observability, PSI + Domain Classifier Drift, Hysteresis + Cooldown FSM | `demos/lec08_drift_hysteresis.py` | `notebooks/lec08_walkthrough.ipynb` |
| `lec-09` | Native TreeSHAP Local Accuracy, Slice Fairness Audit, OWASP LLM Guardrails | `demos/lec09_xai_fairness_owasp.py` | `notebooks/lec09_walkthrough.ipynb` |
| `lec-10` | Cloud FinOps TCO Break-Even RPS, Capacity Planning, Terraform IaC & ML Test Score | `demos/lec10_finops_capacity.py` | `notebooks/lec10_walkthrough.ipynb` |

## Швидкий старт на лекції
```bash
git clone https://github.com/MrTomkaYurii/cloudpulse-ml-lectures.git
cd cloudpulse-ml-lectures
git checkout lec-01
uv sync
uv run python demos/lec01_antipattern_vs_clean.py
```

## Файли лекції 1 (гілка `lec-01`)

| Файл | Навіщо |
|---|---|
| `demos/lec01_full_benchmark.py` | Повний експеримент: усі числа з тексту лекції (близько 15 с) |
| `demos/lec01_antipattern_vs_clean.py` | Коротка версія: 12 000 поїздок, числа інші |
| `demos/lec01_quality_demo.py` | Навмисно зіпсований файл для Ruff і Mypy |
| `uv.lock` | Точні версії всіх пакетів |
| `.devcontainer/devcontainer.json` | Середовище для GitHub Codespaces |

```bash
uv run python demos/lec01_full_benchmark.py
uv run ruff check demos/lec01_quality_demo.py   # знайде 2 помилки, так і задумано
uv run mypy demos/lec01_quality_demo.py         # теж 2
```

## Файли лекції 2 (гілка `lec-02`)

| Файл | Навіщо |
|---|---|
| `src/bikepulse/contracts.py` | Контракт Pandera, карантин, запобіжник |
| `src/bikepulse/features.py` | Ознаки на момент часу |
| `src/bikepulse/pipeline.py`, `dvc.yaml`, `params.yaml` | Три стадії конвеєра DVC |
| `demos/lec02_full_pipeline.py` | Повний експеримент: числа лекції (близько 20 с) |
| `demos/lec02_engines.py` | Pandas, Polars, DuckDB; CSV проти Parquet |
| `demos/lec02_pit_and_dlq.py` | Коротка версія: 5 000 поїздок |
| `tests/` | Перевірки контракту й витоку |

```bash
git checkout lec-02
uv sync
uv run pytest
uv run python demos/lec02_full_pipeline.py
uv run dvc repro        # лише те, що змінилося
```
