"""Strict Pandera Data Contracts for CloudPulse clean trip datasets (v0.2)."""

from __future__ import annotations

from datetime import datetime

import pandera.polars as pa
from pandera.typing.polars import Series


class CleanTripContract(pa.DataFrameModel):
    """Formal Data Contract enforced on validated NYC TLC trips prior to feature engineering."""

    tpep_pickup_datetime: Series[datetime] = pa.Field(nullable=False)
    tpep_dropoff_datetime: Series[datetime] = pa.Field(nullable=False)
    passenger_count: Series[float] = pa.Field(ge=0.0, le=9.0, nullable=False)
    trip_distance: Series[float] = pa.Field(ge=0.1, le=100.0, nullable=False)
    PULocationID: Series[int] = pa.Field(ge=1, le=265, nullable=False)
    DOLocationID: Series[int] = pa.Field(ge=1, le=265, nullable=False)
    duration_min: Series[float] = pa.Field(ge=1.0, le=120.0, nullable=False)
    speed_mph: Series[float] = pa.Field(gt=0.0, le=100.0, nullable=False)

    class Config:
        strict = False
        coerce = True
