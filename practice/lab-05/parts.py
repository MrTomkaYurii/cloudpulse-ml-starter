"""Спільні частини сервісу: база за 40 мс, журнал за 30 мс, модель, яка завантажується 60 мс. Не змінюйте."""

import time

import numpy as np

LOG: list[str] = []
COUNT = {"db_calls": 0, "model_loads": 0}


def fetch_zones(zones: list[int]) -> dict[int, float]:
    """Один похід у базу. Час не залежить від кількості зон."""
    COUNT["db_calls"] += 1
    time.sleep(0.040)
    return {z: 5.0 + z % 17 for z in zones}


def write_log(request_id: str) -> None:
    time.sleep(0.030)
    LOG.append(request_id)


def load_model() -> np.ndarray:
    COUNT["model_loads"] += 1
    time.sleep(0.060)
    return np.array([3.1, 0.8])


def predict(model: np.ndarray, distances: list[float], zone_values: list[float]) -> list[float]:
    return [round(float(model @ np.array([d, z])), 3) for d, z in zip(distances, zone_values, strict=True)]
