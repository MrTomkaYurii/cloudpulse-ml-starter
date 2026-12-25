import polars as pl
import pytest

from bikepulse.contracts import (
    DataContractCircuitBreakerError,
    days_outside_mean,
    make_raw_trips,
    validate_with_quarantine,
)


def test_split_keeps_every_row() -> None:
    raw = make_raw_trips(10_000)
    clean, dlq, rep = validate_with_quarantine(raw)
    assert clean.height + dlq.height == raw.height
    assert rep.dlq_rows == 180 and len(rep.reasons) == 3


def test_breaker_trips_above_limit() -> None:
    raw = make_raw_trips(10_000).with_columns(
        pl.when(pl.int_range(pl.len()) < 600)
        .then(0)
        .otherwise(pl.col("station_id"))
        .alias("station_id")
    )
    with pytest.raises(DataContractCircuitBreakerError):
        validate_with_quarantine(raw)


def test_row_with_two_defects_counted_once() -> None:
    raw = make_raw_trips(1_000, defect_share=0.0)
    first = pl.int_range(pl.len()) == 0
    raw = raw.with_columns(
        pl.when(first)
        .then(-1.0)
        .otherwise(pl.col("distance_km"))
        .alias("distance_km"),
        pl.when(first)
        .then(240.0)
        .otherwise(pl.col("duration_min"))
        .alias("duration_min"),
    )
    _, dlq, rep = validate_with_quarantine(raw)
    assert dlq.height == rep.dlq_rows == 1


def test_miles_pass_range_check_but_fail_daily_mean() -> None:
    clean, _, _ = validate_with_quarantine(make_raw_trips(10_000))
    miles = clean.with_columns(pl.col("distance_km") * 0.621371)
    assert validate_with_quarantine(miles)[2].dlq_rows == 0
    assert days_outside_mean(miles, "distance_km", 2.6, 3.8).height >= 20
    assert days_outside_mean(
        clean.filter(pl.col("pickup_ts").dt.day() < 20), "distance_km", 2.6, 3.8
    ).is_empty()
