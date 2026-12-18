"""Донавчання LightGBM: нові дерева поверх наявної моделі (continued training)."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np


def finetune_booster(
    model: Any,
    x_new: np.ndarray,
    y_new: np.ndarray,
    n_new_trees: int = 50,
    learning_rate: float = 0.03,
) -> Any:
    """Повернути НОВУ модель: старі дерева + n_new_trees, навчені на нових даних.

    Стара модель не змінюється.
    """
    params = model.get_params()
    params.update(n_estimators=n_new_trees, learning_rate=learning_rate)
    tuned = lgb.LGBMRegressor(**params)
    tuned.fit(x_new, y_new, init_model=model.booster_)
    return tuned
