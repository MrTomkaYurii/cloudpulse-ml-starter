"""Донавчання: додає дерева, не псує стару модель і краще працює на нових даних."""

import lightgbm as lgb
import numpy as np

from cloudpulse.models.finetune import finetune_booster


def _rmse(model: object, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((model.predict(x) - y) ** 2)))  # type: ignore[attr-defined]


def test_finetune_adds_trees_and_adapts_to_new_data() -> None:
    rng = np.random.default_rng(42)
    x = rng.random((2000, 4))
    y_old = 10 * x[:, 0] + x[:, 1]
    y_new = 1.4 * y_old + 2.0
    old = lgb.LGBMRegressor(n_estimators=30, random_state=42, verbose=-1).fit(x, y_old)

    tuned = finetune_booster(old, x[:1500], y_new[:1500], n_new_trees=40, learning_rate=0.1)

    assert old.booster_.num_trees() == 30
    assert tuned.booster_.num_trees() == 70
    assert _rmse(tuned, x[1500:], y_new[1500:]) < 0.5 * _rmse(old, x[1500:], y_new[1500:])
