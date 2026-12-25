"""Лекція 4: повернути попередню модель без навчання."""
import os
import time

import mlflow
from mlflow.tracking import MlflowClient

MODEL = "bikepulse_weekly"
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
client = MlflowClient()


def who(alias: str) -> str:
    return client.get_model_version_by_alias(MODEL, alias).version


now, back = who("champion"), who("rollback")
print(f"Було:  @champion = версія {now}, @rollback = версія {back}")
t = time.perf_counter()
client.set_registered_model_alias(MODEL, "champion", back)
client.set_registered_model_alias(MODEL, "rollback", now)
print(f"Стало: @champion = версія {who('champion')}, @rollback = версія {who('rollback')}")
print(f"Відкат зайняв {(time.perf_counter() - t) * 1000:.0f} мс. Навчати нічого не довелося.")
