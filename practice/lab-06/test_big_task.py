"""Відкриті тести великої задачі ЛР 6. Запуск: uv run pytest practice/lab-06/test_big_task.py"""

import numpy as np
import pytest

from cloudpulse.serving.canary_guard import ArmStats, decide_step, in_canary


def arm(requests: int, failures: int = 0, p95: float = 20.0, error: float = 4.0, seed: int = 0) -> ArmStats:
    errors = np.random.default_rng(seed).exponential(error, requests)
    return ArmStats(requests=requests, failures=failures, p95_ms=p95, abs_errors=errors)


def test_good_model_goes_up_step_by_step() -> None:
    ratio, seen = 0.05, []
    for _ in range(4):
        n = 10_000
        chall = round(n * ratio)
        d = decide_step(ratio, arm(max(n - chall, 0)), arm(chall, error=3.5, seed=1))
        seen.append((d.action, d.ratio))
        ratio = d.ratio
        if ratio == 1.0:
            break
    assert seen == [("advance", 0.20), ("advance", 0.50), ("advance", 1.0)]


def test_too_little_data_means_wait() -> None:
    d = decide_step(0.05, arm(950), arm(50))
    assert (d.action, d.ratio) == ("hold", 0.05)


def test_crashing_model_is_stopped_before_enough_data() -> None:
    d = decide_step(0.05, arm(950), arm(50, failures=20))
    assert (d.action, d.ratio) == ("rollback", 0.0)


def test_one_unlucky_failure_is_not_a_reason() -> None:
    assert decide_step(0.05, arm(190), arm(10, failures=1)).action == "hold"


@pytest.mark.parametrize("bad", [{"p95": 40.0}, {"error": 5.2}])
def test_slow_or_worse_model_is_rolled_back(bad: dict) -> None:
    assert decide_step(0.20, arm(4000), arm(1000, seed=1, **bad)).action == "rollback"


def test_broken_split_is_not_judged() -> None:
    """Очікували 20%, прийшло 40%: порівнювати моделі не можна, навіть якщо нова здається кращою."""
    d = decide_step(0.20, arm(3000), arm(2000, error=1.0))
    assert (d.action, d.ratio) == ("invalid", 0.0)


def test_clients_stay_when_share_grows() -> None:
    ids = [f"client-{i}" for i in range(5000)]
    small = {c for c in ids if in_canary(c, 0.05, "june")}
    big = {c for c in ids if in_canary(c, 0.20, "june")}
    assert small < big
    assert len(big) / len(ids) == pytest.approx(0.20, abs=0.02)


def test_new_experiment_gets_other_clients() -> None:
    ids = [f"client-{i}" for i in range(5000)]
    a = {c for c in ids if in_canary(c, 0.20, "june")}
    b = {c for c in ids if in_canary(c, 0.20, "july")}
    assert len(a & b) / len(a) == pytest.approx(0.20, abs=0.05)
