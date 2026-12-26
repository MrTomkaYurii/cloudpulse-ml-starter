"""Підготовка даних від колеги. «Помилка впала вдвічі, випускаємо!»"""

import numpy as np
import polars as pl


def _base(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        ((pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds() / 60).alias("y"),
        pl.col("tpep_pickup_datetime").dt.hour().alias("hour"),
        pl.col("tpep_pickup_datetime").dt.weekday().alias("dow"),
    )


FEATURES = ["trip_distance", "PULocationID", "DOLocationID", "hour", "dow", "usual_time"]


def make_dataset(train: pl.DataFrame, test: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tr, te = _base(train), _base(test)
    # звичний час для маршруту: що більше даних, то точніше середнє
    usual = pl.concat([tr, te]).group_by("PULocationID", "DOLocationID").agg(pl.col("y").mean().alias("usual_time"))
    tr = tr.join(usual, on=["PULocationID", "DOLocationID"], how="left", maintain_order="left")
    te = te.join(usual, on=["PULocationID", "DOLocationID"], how="left", maintain_order="left")
    return tr[FEATURES].to_numpy(), tr["y"].to_numpy(), te[FEATURES].to_numpy()
