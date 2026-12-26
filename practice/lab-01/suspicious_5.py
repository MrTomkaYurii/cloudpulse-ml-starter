"""Підготовка даних від колеги. «Помилка впала вдвічі, випускаємо!»"""

import numpy as np
import polars as pl


def _base(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        ((pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds() / 60).alias("y"),
        pl.col("tpep_pickup_datetime").dt.hour().alias("hour"),
        pl.col("tpep_pickup_datetime").dt.weekday().alias("dow"),
    )


FEATURES = ["trip_distance", "PULocationID", "DOLocationID", "hour", "dow", "tariff"]


def make_dataset(train: pl.DataFrame, test: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def prepare(df: pl.DataFrame) -> pl.DataFrame:
        # тариф: скільки пасажир платить понад ціну милі
        return _base(df).with_columns((pl.col("total_amount") - 2.5 * pl.col("trip_distance")).alias("tariff"))

    tr, te = prepare(train), prepare(test)
    return tr[FEATURES].to_numpy(), tr["y"].to_numpy(), te[FEATURES].to_numpy()
