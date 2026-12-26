"""Завантаження моделі-кандидата. Ваші ворота отримують лише функцію predict."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnxruntime as ort

FEATURES = ["distance", "pickup_zone", "dropoff_zone", "hour", "weekday", "passengers"]
MODELS = Path(__file__).parent / "models"


def load(name: str) -> Callable[[list[dict[str, float]]], np.ndarray]:
    """predict([{"distance": 3.2, "pickup_zone": 161, ...}, ...]) -> хвилини для кожної поїздки."""
    session = ort.InferenceSession(str(MODELS / f"{name}.onnx"), providers=["CPUExecutionProvider"])

    def predict(rows: list[dict[str, float]]) -> np.ndarray:
        x = np.array([[row[f] for f in FEATURES] for row in rows], dtype=np.float32)
        return np.asarray(session.run(None, {"x": x})[0]).ravel()

    return predict
