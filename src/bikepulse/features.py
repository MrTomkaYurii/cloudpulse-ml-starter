"""Ознаки на момент часу (Point-in-Time) для BikePulse (лекція 2)."""

from __future__ import annotations

from datetime import timedelta

import polars as pl


def add_station_eta(
    trips: pl.DataFrame, prior: float, m: float = 10.0, leaky: bool = False
) -> pl.DataFrame:
    """Згладжене середнє попередніх поїздок станції.

    leaky=True навмисно включає поточну поїздку: лише для демонстрації витоку.
    """
    y, n = pl.col("duration_min"), pl.int_range(pl.len())
    total = y.cum_sum() if leaky else y.cum_sum().shift(1, fill_value=0.0)
    count = n + 1 if leaky else n
    return (
        trips.lazy()
        .sort("pickup_ts")
        .with_columns(
            total.over("station_id").alias("past_sum"),
            count.over("station_id").alias("past_cnt"),
        )
        .with_columns(
            ((pl.col("past_sum") + m * prior) / (pl.col("past_cnt") + m)).alias(
                "station_eta"
            )
        )
        .drop("past_sum")
        .collect()
    )


def add_recent_eta(
    trips: pl.DataFrame,
    prior: float,
    k: int = 50,
    m: float = 10.0,
    delay_min: float = 5.0,
) -> pl.DataFrame:
    """Згладжене середнє останніх k поїздок станції, які вже ЗАВЕРШИЛИСЯ і дійшли до сховища.

    Подія стає відомою в момент завершення плюс затримка доставки,
    тому зв'язуємо за known_ts.
    """
    y = pl.col("duration_min")
    known = (
        trips.with_columns(
            (
                pl.col("pickup_ts")
                + pl.duration(seconds=y * 60)
                + timedelta(minutes=delay_min)
            ).alias("known_ts")
        )
        .sort("known_ts")
        .select(
            "station_id",
            "known_ts",
            y.rolling_sum(k, min_samples=1).over("station_id").alias("recent_sum"),
            pl.min_horizontal(
                pl.int_range(pl.len()).over("station_id") + 1, pl.lit(k)
            ).alias("recent_cnt"),
        )
    )
    return (
        trips.sort("pickup_ts")
        .join_asof(
            known,
            left_on="pickup_ts",
            right_on="known_ts",
            by="station_id",
            strategy="backward",
            check_sortedness=False,
        )
        .with_columns(
            pl.col("recent_sum").fill_null(0.0), pl.col("recent_cnt").fill_null(0)
        )
        .with_columns(
            ((pl.col("recent_sum") + m * prior) / (pl.col("recent_cnt") + m)).alias(
                "recent_eta"
            )
        )
        .drop("recent_sum", "known_ts")
    )


def online_snapshot(
    trips: pl.DataFrame, prior: float, m: float = 10.0
) -> pl.DataFrame:
    """Останній відомий стан кожної станції для онлайн-прогнозу."""
    return (
        trips.group_by("station_id")
        .agg(
            ((pl.col("duration_min").sum() + m * prior) / (pl.len() + m)).alias(
                "station_eta"
            ),
            pl.len().alias("past_cnt"),
            pl.col("pickup_ts").max().alias("updated_ts"),
        )
        .sort("station_id")
    )
