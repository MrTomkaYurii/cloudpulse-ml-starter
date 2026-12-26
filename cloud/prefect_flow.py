"""Конвеєр перенавчання ЛР 4 як потік Prefect: кожен крок видно окремою задачею.

Локально:      uv run --with "prefect>=3.4,<4" python cloud/prefect_flow.py
Prefect Cloud: uv run --with "prefect>=3.4,<4" prefect deploy --all   (опис запуску в prefect.yaml)

Код конвеєра в ct_pipeline.py не змінюється: підміняємо лише функцію, яка виконує один крок.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

from prefect import flow, get_run_logger, task
from prefect.blocks.system import Secret
from prefect.runtime import task_run

from cloudpulse.config import load_config
from cloudpulse.pipelines import ct_pipeline
from cloudpulse.pipelines.ct_pipeline import StepRecord

# Блок Secret у Prefect -> змінна середовища, яку читає проєкт
SECRETS = {
    "neon-database-url": "NEON_DATABASE_URL",
    "mlflow-tracking-uri": "MLFLOW_TRACKING_URI",
    "mlflow-tracking-username": "MLFLOW_TRACKING_USERNAME",
    "mlflow-tracking-password": "MLFLOW_TRACKING_PASSWORD",
}


def load_secrets() -> list[str]:
    """Дістає секрети з Prefect. Чого немає, те лишається локальним: SQLite і mlflow.db."""
    found = []
    for block, env in SECRETS.items():
        if os.getenv(env):
            found.append(f"{env} (середовище)")
            continue
        try:
            os.environ[env] = str(Secret.load(block).get())
            found.append(f"{env} (блок {block})")
        except ValueError:  # такого блоку не створено
            continue
    # Prefect приносить SQLAlchemy 2.0, а вона для postgresql:// шукає psycopg2. У проєкті psycopg 3.
    url = os.getenv("NEON_DATABASE_URL", "")
    if url.startswith(("postgresql://", "postgres://")):
        os.environ["NEON_DATABASE_URL"] = "postgresql+psycopg://" + url.split("://", 1)[1]
    return found


def prefect_step[T](
    step_name: str, fn: Callable[[], T], retries: int = 3, backoff_seconds: float = 2.0
) -> tuple[T, StepRecord]:
    """Той самий контракт, що й run_step_with_retry, але повторні спроби робить Prefect."""

    @task(name=step_name, retries=retries - 1, retry_delay_seconds=backoff_seconds)
    def step() -> tuple[T, int]:
        return fn(), int(task_run.run_count or 1)

    t0 = time.perf_counter()
    result, attempts = step()
    return result, StepRecord(step_name, "SUCCESS", attempts, round(time.perf_counter() - t0, 3), False)


@flow(name="cloudpulse-retrain", log_prints=True)
def retrain_flow(oot_month: str = "2024-03", config: str = "configs/base.yaml") -> str:
    """Дані -> ознаки -> база -> навчання -> ворота -> просування."""
    log = get_run_logger()
    log.info("Секрети: %s", ", ".join(load_secrets()) or "не задано, працюємо з локальними файлами")
    with patch.object(ct_pipeline, "run_step_with_retry", prefect_step):
        res = ct_pipeline.run_continuous_training_dag(
            load_config(Path(config)),
            oot_month=oot_month,
            run_label="prefect",
            figures_dir=Path("reports/figures"),
        )
    verdict = "APPROVED" if res.decision.approved else "REJECTED"
    log.info(
        "Рішення воріт: %s, покращення %.1f%%, рядків у базі: %d, версія моделі: %s",
        verdict,
        res.decision.improvement_pct,
        res.online_features_upserted,
        res.promoted_version,
    )
    return verdict


if __name__ == "__main__":
    retrain_flow()
