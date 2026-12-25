"""Довіра: внески, рівень тривоги, особисті дані."""
import numpy as np
import pytest

from bikepulse.copilot import plain, redact, severity, verdict
from bikepulse.explain import shapley, weights


def test_shapley_adds_up_and_ignores_useless_feature():
    f = lambda x: 3 * x[:, 0] + x[:, 0] * x[:, 1]  # noqa: E731
    back = np.random.default_rng(3).normal(size=(50, 3))
    base, phi = shapley(f, np.array([1., 2., 9.]), back)
    assert base + phi.sum() == pytest.approx(f(np.array([[1., 2., 9.]]))[0], abs=1e-4)
    assert phi[2] == pytest.approx(0, abs=1e-9)
    assert weights(6).shape == (6, 64)


def test_severity_does_not_read_comments():
    f = {"psi_max": .05, "auc": .5, "refused": 0., "mae": 3.4, "mae_ref": 1.64}
    assert (severity(f), verdict(f)) == ("HIGH", "змінилося місто")


def test_redact_keeps_measurements():
    t = redact("Дзвоніть +380 50 123 45 67 або a.b@c.ua, PSI 0.142857143, 2026")
    assert "123" not in t and "@" not in t and "0.142857143" in t and "2026" in t
    assert plain("Міст, закрито!") == "міст закрито"
