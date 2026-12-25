"""Контракт даних BikePulse, карантин і запобіжник (лекція 2)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandera.polars as pa
import polars as pl
from pandera.errors import SchemaErrors

from bikepulse.data import generate_bikepulse_trips


class DataContractCircuitBreakerError(RuntimeError):
    """Браку забагато: конвеєр має зупинитися."""


class BikePulseTripSchema(pa.DataFrameModel):
    """Угода про те, якою має бути поїздка BikePulse."""

    pickup_ts: datetime
    station_id: int = pa.Field(ge=1, le=40)
    distance_km: float = pa.Field(gt=0.0, le=50.0)
    duration_min: float = pa.Field(ge=0.5, le=90.0)


@dataclass(frozen=True)
class QuarantineReport:
    total_rows: int
    clean_rows: int
    dlq_rows: int
    bad_ratio: float
    reasons: dict[str, int]


def make_raw_trips(
    n_rows: int = 150_000, seed: int = 42, defect_share: float = 0.006
) -> pl.DataFrame:
    """Чисті поїздки, у які навмисно додано три види дефектів, порівну."""
    df = generate_bikepulse_trips(n_rows=n_rows, seed=seed, inject_defects=False)
    k = int(defect_share * n_rows)
    bad = np.random.default_rng(seed).choice(n_rows, size=3 * k, replace=False)
    df.loc[bad[:k], "duration_min"] = 240.0  # велосипед не закрили в замку
    df.loc[bad[k : 2 * k], "distance_km"] = -0.5  # збій GPS
    df.loc[bad[2 * k :], "station_id"] = 0  # нова прошивка термінала
    return pl.from_pandas(df)


def validate_with_quarantine(
    df: pl.DataFrame, max_bad_ratio: float = 0.05
) -> tuple[pl.DataFrame, pl.DataFrame, QuarantineReport]:
    """Ділить дані на чисті й карантин; зупиняється, якщо браку забагато."""
    if df.is_empty():
        raise DataContractCircuitBreakerError("Порожній вхідний набір")
    try:
        BikePulseTripSchema.validate(df, lazy=True)
        cases = pl.DataFrame(schema={"index": pl.UInt32, "reason": pl.String})
    except SchemaErrors as err:
        found = err.failure_cases
        # немає колонки або хибний тип: рядків не розділити
        if found["index"].null_count():
            raise
        cases = found.select(
            pl.col("index").cast(pl.UInt32),
            (pl.col("column") + ": " + pl.col("check")).alias("reason"),
        )
    per_row = cases.group_by("index").agg(
        pl.col("reason").sort().str.join("; ").alias("dlq_reason")
    )
    marked = (
        df.with_row_index("index")
        .join(per_row, on="index", how="left", maintain_order="left")
        .drop("index")
    )
    clean = marked.filter(pl.col("dlq_reason").is_null()).drop("dlq_reason")
    dlq = marked.filter(pl.col("dlq_reason").is_not_null())
    ratio = dlq.height / df.height
    reasons = {
        k: n for k, n in dlq["dlq_reason"].value_counts(sort=True).iter_rows()
    }
    if ratio > max_bad_ratio:
        raise DataContractCircuitBreakerError(
            f"Circuit Breaker TRIPPED: bad_ratio={ratio:.2%} "
            f"> {max_bad_ratio:.2%}, причини: {reasons}"
        )
    return (
        clean,
        dlq,
        QuarantineReport(df.height, clean.height, dlq.height, ratio, reasons),
    )


def days_outside_mean(
    df: pl.DataFrame, column: str, low: float, high: float
) -> pl.DataFrame:
    """Дні, у які середнє колонки вийшло за межі.

    Ловить зміну одиниць, якої не видно в окремому рядку.
    """
    return (
        df.group_by(pl.col("pickup_ts").dt.date().alias("day"))
        .agg(pl.col(column).mean().alias("mean"), pl.len().alias("rows"))
        .filter(~pl.col("mean").is_between(low, high))
        .sort("day")
    )
