"""Тести лекції 3: формула межі, покриття, групи, безпечний файл."""
import math
from pathlib import Path

import numpy as np
import pytest
import skops.io as sio

from bikepulse.conformal import adaptive_half_widths, conformal_quantile, coverage, group_quantiles
from bikepulse.registry import UnsafeModelError, load_model

NINE = np.array([0.8, 2.7, 0.4, 3.8, 1.1, 1.5, 4.1, 1.9, 2.3])  # таблиця 3.3 з лекції


def test_example_from_lecture():
    assert conformal_quantile(NINE, 0.20) == 3.8
    assert conformal_quantile(NINE, 0.10) == 4.1


def test_too_few_points_gives_infinite_bound():
    assert conformal_quantile(NINE, 0.05) == math.inf


def test_coverage_is_kept_when_data_do_not_change():
    rng = np.random.default_rng(0)
    c = [coverage(rng.normal(size=500), conformal_quantile(np.abs(rng.normal(size=200)), 0.1)) for _ in range(400)]
    assert 0.89 < np.mean(c) < 0.92


def test_each_group_gets_its_own_bound():
    q = group_quantiles(np.r_[np.ones(50), 5 * np.ones(50)], np.r_[np.zeros(50), np.ones(50)], 0.1)
    assert q == {0: 1.0, 1: 5.0}


def test_adaptive_bound_grows_after_shift():
    rng = np.random.default_rng(1)
    w = adaptive_half_widths(rng.normal(size=500), rng.normal(0, 3, size=800), 0.1)
    assert w[-100:].mean() > 2.5 * w[0]


def test_unknown_type_is_blocked(tmp_path: Path):
    p = tmp_path / "m.skops"
    sio.dump({"model": print}, p)
    with pytest.raises(UnsafeModelError):
        load_model(p)
