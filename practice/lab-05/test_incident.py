"""Чи сервіс справді став швидким. Перевіряє ваш practice/lab-05/fixed_service.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from load_test import measure  # noqa: E402


def test_fixed_service_is_fast_and_correct() -> None:
    r = measure("fixed")
    assert r["correct"], "прогнози змінилися: швидкість не можна купувати помилками"
    assert r["logged"] == r["requests"], "кожен запит має лишитися в журналі"
    assert r["model_loads"] == 1, r
    assert r["db_calls"] <= 100, r
    assert r["p95_ms"] < 300, r
