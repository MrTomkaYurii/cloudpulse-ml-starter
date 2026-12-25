from datetime import date

import numpy as np
import pytest
from sqlalchemy import create_engine, select

from bikepulse.gates import GateConfig, decide, paired_bootstrap
from bikepulse.online_store import meta, online, upsert

HUB = np.arange(1000) < 100


def run(d_other, d_hub, p95=1.0, noise=0.3):
    rng = np.random.default_rng(0)
    new = np.full(1000, 2.0) + rng.normal(0, noise, 1000)
    return decide(new + np.where(HUB, d_hub, d_other), new, {"хаби": HUB}, p95, 1.0)


def test_good_model_passes():
    assert run(0.2, 0.2).approved


def test_worse_hubs_are_stopped():
    r = run(0.4, -1.0)
    assert r.gain > 0.05 and r.failed == ("3 групи",)


def test_slow_model_is_stopped():
    assert run(0.2, 0.2, p95=50).failed == ("4 швидкість і розмір",)


def test_noise_is_not_a_gain():
    rng = np.random.default_rng(1)
    a, b = rng.normal(2, 1, 200), rng.normal(2, 1, 200)
    assert "2 випадковість" in decide(a, b, {}, 1, 1, GateConfig(min_gain=-1)).failed


def test_p_value_is_never_zero():
    assert run(0.4, 0.4).p_value > 0


def test_different_trips_are_refused():
    with pytest.raises(ValueError):
        decide(np.ones(3), np.ones(4), {}, 1, 1)


def test_bootstrap_is_repeatable():
    d = np.array([0.3, 0.2, 0.4, -0.1, 0.2])
    assert np.array_equal(paired_bootstrap(d, 50), paired_bootstrap(d, 50))


def rows(k):
    return [{"station_id": i, "is_hub": i < 5, "avg_duration_7d": 10.0 + k, "demand_ratio_24h": 1.0} for i in range(1, 41)]


def test_upsert_twice_keeps_forty_rows(tmp_path):
    e = create_engine(f"sqlite:///{tmp_path}/t.db")
    meta.create_all(e)
    assert upsert(e, rows(0), date(2026, 3, 22)) == 40
    assert upsert(e, rows(1), date(2026, 3, 22)) == 40


def test_old_run_does_not_overwrite_new(tmp_path):
    e = create_engine(f"sqlite:///{tmp_path}/t.db")
    meta.create_all(e)
    upsert(e, rows(5), date(2026, 3, 29))
    upsert(e, rows(0), date(2026, 3, 15))
    with e.connect() as c:
        assert c.execute(select(online.c.avg_duration_7d)).scalars().first() == 15.0
