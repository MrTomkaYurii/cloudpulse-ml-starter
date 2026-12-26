"""Відкриті тести великої задачі ЛР 1. Запуск: uv run pytest practice/lab-01/test_big_task.py"""

import numpy as np
import pytest

from cloudpulse.evaluation.rolling_origin import rolling_origin_splits, summarize_folds

DAY = np.timedelta64(1, "D")
HOUR = np.timedelta64(1, "h")


@pytest.fixture()
def times() -> np.ndarray:
    """30 діб, поїздка кожні 10 хвилин, рядки навмисно перемішані."""
    ts = np.datetime64("2024-01-01T00:00:00", "us") + np.arange(30 * 144) * np.timedelta64(10, "m")
    return np.random.default_rng(1).permutation(ts)


def test_test_windows_follow_each_other(times: np.ndarray) -> None:
    folds = rolling_origin_splits(times, n_folds=4, test_days=5)
    assert len(folds) == 4
    for (_, a), (_, b) in zip(folds, folds[1:], strict=False):
        assert times[a].max() < times[b].min()
        assert not set(a) & set(b)
    assert times[folds[-1][1]].max() == times.max(), "останній іспит має закінчуватися останньою поїздкою"


def test_train_is_strictly_before_test_with_gap(times: np.ndarray) -> None:
    for train, test in rolling_origin_splits(times, n_folds=3, test_days=4, gap_hours=6):
        assert times[test].min() - times[train].max() >= 6 * HOUR


def test_expanding_keeps_all_history(times: np.ndarray) -> None:
    folds = rolling_origin_splits(times, n_folds=3, test_days=5)
    assert all(times[tr].min() == times.min() for tr, _ in folds)
    assert len(folds[0][0]) < len(folds[1][0]) < len(folds[2][0])


def test_sliding_keeps_window_length(times: np.ndarray) -> None:
    folds = rolling_origin_splits(times, n_folds=3, test_days=4, mode="sliding", train_days=7)
    for train, _ in folds:
        assert times[train].max() - times[train].min() <= 7 * DAY
        assert abs(len(train) - 7 * 144) <= 1


@pytest.mark.parametrize(
    "bad",
    [
        {"n_folds": 0, "test_days": 5},
        {"n_folds": 3, "test_days": 0},
        {"n_folds": 7, "test_days": 5},
        {"n_folds": 2, "test_days": 5, "mode": "sliding"},
        {"n_folds": 2, "test_days": 5, "mode": "random"},
    ],
)
def test_impossible_requests_are_rejected(times: np.ndarray, bad: dict) -> None:
    with pytest.raises(ValueError):
        rolling_origin_splits(times, **bad)


def test_summary_counts_wins() -> None:
    out = summarize_folds({"a": [5.0, 5.2, 5.4], "b": [5.1, 5.1, 5.0]})
    assert out["a"]["wins"] == 1 and out["b"]["wins"] == 2
    assert out["a"]["worst"] == pytest.approx(5.4)
    assert out["b"]["mean"] == pytest.approx(5.0667, abs=1e-3)
