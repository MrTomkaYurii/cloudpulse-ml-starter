"""Чому саме такий прогноз: точні внески Шеплі для шести ознак (лекція 7).

Шість ознак дають лише 2^6 = 64 набори, тож рахуємо чесно за означенням. LightGBM сервісу для цього не потрібен.
"""
from __future__ import annotations

from collections.abc import Callable
from itertools import product
from math import factorial

import numpy as np

Predict = Callable[[np.ndarray], np.ndarray]


def coalitions(m: int) -> np.ndarray:
    """Усі набори ознак: 1 означає «беремо з нашої поїздки», 0 «беремо з чужої»."""
    return np.array(list(product([0, 1], repeat=m)), dtype=bool)


def weights(m: int) -> np.ndarray:
    """Матриця m × 2^m: з якою вагою прогноз кожного набору входить у внесок кожної ознаки."""
    z = coalitions(m)
    size = z.sum(1)
    w = np.zeros((m, len(z)))
    for i in range(m):
        for k, row in enumerate(z):
            s = size[k] - row[i]  # скільки інших ознак уже відомо
            w[i, k] = (1 if row[i] else -1) * factorial(s) * factorial(m - s - 1) / factorial(m)
    return w


def shapley(predict: Predict, x: np.ndarray, background: np.ndarray) -> tuple[float, np.ndarray]:
    """Повертає середній прогноз на чужих поїздках і внесок кожної ознаки в хвилинах."""
    z = coalitions(len(x))
    rows = np.where(z[:, None, :], x, background)  # набори × чужі поїздки × ознаки
    value = predict(rows.reshape(-1, len(x)).astype(np.float32)).reshape(len(z), -1).mean(1)
    return float(value[0]), weights(len(x)) @ value
