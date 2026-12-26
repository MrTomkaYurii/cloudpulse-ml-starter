"""Відкриті тести великої задачі ЛР 3. Запуск: uv run pytest practice/lab-03/test_big_task.py"""

import numpy as np
import pytest

from cloudpulse.evaluation.group_conformal import calibrate_by_group, coverage_by_group, group_intervals


def trips(seed: int, n: int = 12_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Місто з малою помилкою, аеропорти з великою, острів лише з кількома поїздками."""
    rng = np.random.default_rng(seed)
    groups = rng.choice(["city", "airport", "island"], size=n, p=[0.90, 0.098, 0.002])
    scale = np.where(groups == "airport", 9.0, 3.0)
    pred = rng.uniform(15, 60, n)
    return pred + rng.normal(0, scale), pred, groups


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
def test_every_large_group_gets_promised_coverage(alpha: float) -> None:
    cal = calibrate_by_group(*trips(1), alpha=alpha)
    y, pred, groups = trips(2)
    cover = coverage_by_group(y, *group_intervals(pred, groups, cal), groups)
    for g in ("city", "airport"):
        assert abs(cover[g] - (1 - alpha)) < 0.035, f"{g}: {cover[g]:.3f}"


def test_harder_group_has_wider_interval() -> None:
    cal = calibrate_by_group(*trips(1))
    assert cal.group_q["airport"] > 2 * cal.group_q["city"]


def test_small_and_unknown_groups_use_common_margin() -> None:
    cal = calibrate_by_group(*trips(1), min_group_size=100)
    assert "island" not in cal.group_q and cal.group_size["island"] < 100
    low, high = group_intervals(np.array([30.0, 30.0]), np.array(["island", "mars"]), cal)
    assert high - 30.0 == pytest.approx([cal.global_q] * 2)
    assert 30.0 - low == pytest.approx([cal.global_q] * 2)


def test_lower_bound_is_physical() -> None:
    cal = calibrate_by_group(*trips(1))
    low, _ = group_intervals(np.array([1.0]), np.array(["airport"]), cal, min_eta=0.5)
    assert low[0] == 0.5


def test_bad_input_is_rejected() -> None:
    y, pred, groups = trips(1, 200)
    with pytest.raises(ValueError):
        calibrate_by_group(y, pred[:-1], groups)
    with pytest.raises(ValueError):
        calibrate_by_group(y, pred, groups, alpha=1.0)
