"""Чи справді витік усунено. Перевіряє ваш practice/lab-01/fixed.py (функція make_dataset)."""

import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from cloudpulse.data.loader import generate_synthetic_trips

sys.path.insert(0, str(Path(__file__).parent))
from run_incident import load, score  # noqa: E402


def test_future_outcomes_do_not_change_anything() -> None:
    """Міняємо те, що стане відомо лише після лютневих поїздок. Підготовка не має цього помітити."""
    train = generate_synthetic_trips(800, seed=3, month="2024-01")
    test = generate_synthetic_trips(400, seed=4, month="2024-02")
    broken = test.with_columns(
        (pl.col("tpep_dropoff_datetime") + timedelta(minutes=37)).alias("tpep_dropoff_datetime"),
        (pl.col("total_amount") * 3).alias("total_amount"),
    )
    make = load("fixed").make_dataset
    for name, a, b in zip(("x_train", "y_train", "x_test"), make(train, test), make(train, broken), strict=True):
        assert np.array_equal(np.nan_to_num(a), np.nan_to_num(b)), f"{name} залежить від майбутнього"


def test_quality_is_honest() -> None:
    assert 1.9 < score(load("fixed")) < 3.3
