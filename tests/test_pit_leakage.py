"""Змінюємо майбутнє: ознаки минулого не мають зрушити."""

from datetime import timedelta

import polars as pl
import pytest

from bikepulse.contracts import make_raw_trips, validate_with_quarantine
from bikepulse.features import add_recent_eta, add_station_eta

COLS = {"station": "station_eta", "recent": "recent_eta"}


def shift_after_change(build, col: str) -> float:
    clean, _, _ = validate_with_quarantine(make_raw_trips(20_000))
    clean = clean.sort("pickup_ts")
    cut = clean["pickup_ts"][int(0.7 * clean.height)]
    prior = float(clean.filter(pl.col("pickup_ts") < cut)["duration_min"].mean())
    changed = clean.with_columns(
        pl.when(pl.col("pickup_ts") >= cut)
        .then(999.0)
        .otherwise(pl.col("duration_min"))
        .alias("duration_min")
    )
    a, b = (
        build(d, prior).filter(pl.col("pickup_ts") <= cut)[col]
        for d in (clean, changed)
    )
    return float((a - b).abs().max())


@pytest.mark.parametrize(
    "name,build", [("station", add_station_eta), ("recent", add_recent_eta)]
)
def test_past_features_ignore_future(name, build) -> None:
    assert shift_after_change(build, COLS[name]) == 0.0


def test_the_test_catches_a_leak() -> None:
    assert (
        shift_after_change(
            lambda d, p: add_station_eta(d, p, leaky=True), "station_eta"
        )
        > 0.0
    )


def test_unfinished_trip_is_not_used() -> None:
    clean, _, _ = validate_with_quarantine(make_raw_trips(5_000))
    t = clean["pickup_ts"].min()
    two = pl.DataFrame(
        {
            "pickup_ts": [t, t + timedelta(minutes=10)],
            "station_id": [7, 7],
            "duration_min": [30.0, 5.0],
        }
    )
    assert add_recent_eta(two, prior=15.0)["recent_cnt"].to_list() == [0, 0]
