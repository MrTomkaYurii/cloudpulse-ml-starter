"""Відкриті тести великої задачі ЛР 7. Запуск: uv run pytest practice/lab-07/test_big_task.py"""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

from cloudpulse.evaluation.release_gate import check_release

sys.path.insert(0, str(Path(__file__).parent))
from candidate import load  # noqa: E402

BAD = [f"bad_{i}" for i in range(1, 6)]


@pytest.mark.parametrize("name", ["good_1", "good_2"])
def test_good_models_pass(name: str) -> None:
    assert check_release(load(name)) == []


def test_most_broken_models_are_stopped() -> None:
    caught = {name: check_release(load(name)) for name in BAD}
    missed = [name for name, problems in caught.items() if not problems]
    assert len(missed) <= 1, f"пропущено: {missed}"


def test_model_that_returns_nan_or_crashes_is_stopped() -> None:
    good = load("good_1")

    def nan(rows: list[dict[str, float]]) -> np.ndarray:
        return good(rows) * np.nan

    def crash(rows: list[dict[str, float]]) -> np.ndarray:
        raise RuntimeError("shape mismatch")

    assert check_release(nan) and check_release(crash)


def test_wrong_units_are_stopped() -> None:
    good = load("good_1")
    assert check_release(lambda rows: good(rows) * 60), "секунди замість хвилин"
    assert check_release(lambda rows: good(rows) / 60), "години замість хвилин"


def test_gate_is_fast_and_repeatable() -> None:
    t0 = time.perf_counter()
    assert check_release(load("bad_1")) == check_release(load("bad_1"))
    assert time.perf_counter() - t0 < 20
