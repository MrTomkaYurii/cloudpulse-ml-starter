"""Відкриті тести великої задачі ЛР 9. Запуск: uv run pytest practice/lab-09/test_big_task.py"""

import numpy as np
import pytest

from cloudpulse.explainability.group_correction import (
    accept_correction,
    apply_correction,
    compare_groups,
    fit_group_correction,
)


def trips(seed: int, n: int = 9000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Для аеропортів модель занижує час на 4 хв. На острові лише кілька десятків поїздок."""
    rng = np.random.default_rng(seed)
    groups = rng.choice(["city", "airport", "island"], size=n, p=[0.88, 0.115, 0.005])
    y = rng.uniform(10, 60, n)
    return y, y + rng.normal(0, 4, n) - 4.0 * (groups == "airport"), groups


def test_correction_removes_bias_on_new_trips() -> None:
    corr = fit_group_correction(*trips(1))
    y, pred, groups = trips(2)
    table = compare_groups(y, pred, apply_correction(pred, groups, corr), groups)
    assert table["airport"]["bias_before"] < -3.5
    assert abs(table["airport"]["bias_after"]) < 0.8
    assert table["airport"]["rmse_after"] < table["airport"]["rmse_before"]
    assert abs(table["city"]["rmse_after"] - table["city"]["rmse_before"]) < 0.05


def test_small_group_is_left_alone() -> None:
    corr = fit_group_correction(*trips(1), min_group_size=200)
    assert "island" not in corr.shift
    assert apply_correction(np.array([20.0]), np.array(["island"]), corr)[0] == 20.0
    assert apply_correction(np.array([20.0]), np.array(["mars"]), corr)[0] == 20.0


def test_shrinkage_makes_small_samples_careful() -> None:
    y, pred, groups = np.full(300, 24.0), np.full(300, 20.0), np.full(300, "airport")
    assert fit_group_correction(y, pred, groups, shrinkage=0).shift["airport"] == pytest.approx(4.0)
    assert fit_group_correction(y, pred, groups, shrinkage=100).shift["airport"] == pytest.approx(3.0)


def test_answer_stays_physical() -> None:
    y, pred, groups = np.full(300, 5.0), np.full(300, 20.0), np.full(300, "city")
    corr = fit_group_correction(y, pred, groups)
    assert apply_correction(np.array([1.0]), np.array(["city"]), corr, min_eta=0.5)[0] == 0.5


def test_good_correction_is_accepted_and_harmful_is_not() -> None:
    corr = fit_group_correction(*trips(1))
    y, pred, groups = trips(2)
    ok, why = accept_correction(y, pred, apply_correction(pred, groups, corr), groups)
    assert ok and why == []
    robbed = pred + np.where(groups == "airport", 4.0, 2.5)
    ok, why = accept_correction(y, pred, robbed, groups)
    assert not ok and any("city" in w for w in why), "аеропортам краще, але місту гірше"


def test_different_lengths_are_rejected() -> None:
    y, pred, groups = trips(1, 100)
    with pytest.raises(ValueError):
        fit_group_correction(y, pred[:-1], groups)
