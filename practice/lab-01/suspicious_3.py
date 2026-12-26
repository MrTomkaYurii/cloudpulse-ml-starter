"""Підготовка даних від колеги. «Помилка впала вдвічі, випускаємо!»"""

import numpy as np
import polars as pl


def _base(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        ((pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds() / 60).alias("y"),
        pl.col("tpep_pickup_datetime").dt.hour().alias("hour"),
        pl.col("tpep_pickup_datetime").dt.weekday().alias("dow"),
    )


FEATURES = ["trip_distance", "PULocationID", "DOLocationID", "hour", "dow", "shift_minute"]


def make_dataset(train: pl.DataFrame, test: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def prepare(df: pl.DataFrame) -> pl.DataFrame:
        # хвилина зміни водія, коли таксометр закрив поїздку
        hour_start = pl.col("tpep_pickup_datetime").dt.truncate("1h")
        minute = (pl.col("tpep_dropoff_datetime") - hour_start).dt.total_seconds() / 60
        return _base(df).with_columns((minute - pl.col("tpep_pickup_datetime").dt.minute()).alias("shift_minute"))

    tr, te = prepare(train), prepare(test)
    return tr[FEATURES].to_numpy(), tr["y"].to_numpy(), te[FEATURES].to_numpy()
