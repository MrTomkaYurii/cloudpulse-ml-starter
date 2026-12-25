"""Нагляд: автомат рішень, PSI, суддя."""
import numpy as np
import pytest

from bikepulse.monitoring.drift import domain_auc, psi
from bikepulse.monitoring.trigger import Action, Window, decide

OK = Window(0.02, 0.50, 0.0, 1.8)
HOT = Window(3.1, 0.99, 0.0, 1.8)
BAD = Window(0.03, 0.50, 0.0, 3.4)
BROKEN = Window(8.3, 1.0, 0.6, 2.5)


@pytest.mark.parametrize(("days", "hours", "failed", "want"), [
    ([OK, OK], 999, False, Action.OK),
    ([OK, HOT], 999, False, Action.WATCH),          # дрейф без шкоди не лікуємо
    ([OK, BAD], 999, False, Action.WATCH),          # одна погана доба ще не доказ
    ([BAD, BAD], 999, False, Action.RETRAIN),
    ([BAD, BAD], 24, False, Action.COOLDOWN),
    ([BAD, BAD], 999, True, Action.CALL_HUMAN),
    ([BAD, BROKEN], 999, False, Action.FIX_DATA),   # на зламаних даних не вчимося
    ([BAD, Window(0.03, 0.5, 0.0, None)], 999, False, Action.OK),
])
def test_trigger(days, hours, failed, want):
    assert decide(days, hours, failed) == want


def test_psi_zero_for_same_and_grows_with_shift():
    x = np.random.default_rng(1).normal(size=20_000)
    assert psi(x, x) < 1e-6 < psi(x, x + 0.2) < psi(x, x + 1)


def test_domain_auc_sees_broken_link_between_features():
    import pandas as pd
    g = np.random.default_rng(2)
    a = g.normal(size=2000)
    ref = pd.DataFrame({"a": a, "b": a + g.normal(size=2000) * .1})
    cur = pd.DataFrame({"a": a, "b": g.permutation(ref["b"].to_numpy())})  # кожна ознака окремо не змінилася
    assert psi(ref["b"], cur["b"]) < 0.01
    assert domain_auc(ref, cur) > 0.8
