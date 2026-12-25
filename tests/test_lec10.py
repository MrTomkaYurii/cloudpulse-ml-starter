"""Гроші: рахунок, межа, копії, бюджет помилок."""
import pytest

from bikepulse.finops import breakeven, error_budget_minutes, replicas, run_cost


def test_money():
    assert run_cost(1_000_000, 10) == 0  # безкоштовна частка
    assert run_cost(1e6, 110, free=False) > 1.8 * run_cost(1e6, 10, free=False)
    n = breakeven(12.23, ms=10)
    assert run_cost(n, 10) == pytest.approx(12.23, abs=0.01)
    assert replicas(500, 451) == 3 and error_budget_minutes(.999) == pytest.approx(43.2)
