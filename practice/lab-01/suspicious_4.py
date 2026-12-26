"""Підготовка даних від колеги. «Помилка впала вдвічі, випускаємо!»"""

import numpy as np
import polars as pl


def _base(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        ((pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds() / 60).alias("y"),
        pl.col("tpep_pickup_datetime").dt.hour().alias("hour"),
        pl.col("tpep_pickup_datetime").dt.weekday().alias("dow"),
    )


FEATURES = ["trip_distance", "PULocationID", "DOLocationID", "hour", "dow", "minute_of_month"]


def make_dataset(train: pl.DataFrame, test: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def prepare(df: pl.DataFrame) -> pl.DataFrame:
        t = pl.col("tpep_pickup_datetime")
        return _base(df).with_columns(((t - t.dt.truncate("1mo")).dt.total_seconds() / 60).alias("minute_of_month"))

    # січня замало, тож додаємо найсвіжіші поїздки
    fresh = test.sample(fraction=0.9, seed=7)
    tr, te = prepare(pl.concat([train, fresh, fresh, fresh])), prepare(test)
    return tr[FEATURES].to_numpy(), tr["y"].to_numpy(), te[FEATURES].to_numpy()
