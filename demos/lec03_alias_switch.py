"""Лекція 3: заміна моделі й повернення без нового навчання. Змінюється лише вказівник."""
import logging
import os
import time

import mlflow
from mlflow.tracking import MlflowClient

from bikepulse.data import generate_bikepulse_trips

logging.getLogger("mlflow").setLevel(logging.ERROR)
MODEL = "bikepulse_eta"
FEATURES = ["station_id", "is_hub", "distance_km", "hour", "is_weekend", "temp_c"]


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
    client = MlflowClient()
    trip = generate_bikepulse_trips(n_rows=6000, inject_defects=False)[FEATURES].tail(1)

    def show(step: str) -> None:
        v = client.get_model_version_by_alias(MODEL, "champion").version
        p = mlflow.sklearn.load_model(f"models:/{MODEL}@champion").predict(trip)[0]
        print(f"{step:34s}@champion -> версія {v}, прогноз {p:.2f} хв")

    old = client.get_model_version_by_alias(MODEL, "champion").version
    new = client.get_model_version_by_alias(MODEL, "challenger").version
    show("1. Було")
    t = time.perf_counter()
    client.set_registered_model_alias(MODEL, "rollback", old)
    client.set_registered_model_alias(MODEL, "champion", new)
    ms = (time.perf_counter() - t) * 1000
    show("2. Підвищили претендента")
    client.set_registered_model_alias(MODEL, "champion", client.get_model_version_by_alias(MODEL, "rollback").version)
    show("3. Помітили проблему, повернули")
    client.delete_registered_model_alias(MODEL, "rollback")
    print(f"Перемикання двох вказівників: {ms:.0f} мс. Файли моделей не змінилися.")


if __name__ == "__main__":
    main()
