"""Pydantic v2 API contracts for CloudPulse ETA prediction service (v0.5)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Raw pickup-time event contract — zero client-supplied rolling features (no skew!)."""

    pickup_zone: int = Field(..., ge=1, le=265, description="NYC TLC PULocationID (1..265)")
    dropoff_zone: int = Field(..., ge=1, le=265, description="NYC TLC DOLocationID (1..265)")
    trip_distance: float = Field(..., ge=0.1, le=100.0, description="Trip distance in miles")
    pickup_datetime: datetime = Field(..., description="ISO-8601 pickup timestamp")
    passenger_count: float = Field(default=1.0, ge=0.0, le=9.0)
    client_id: str = Field(default="anonymous", max_length=64)


class PredictResponse(BaseModel):
    """Structured ETA prediction with guaranteed Split Conformal uncertainty interval."""

    request_id: str
    eta_minutes: float
    interval_low: float
    interval_high: float
    confidence_level: float = 0.90
    model_version: str
    model_alias: str
    latency_ms: float
    feature_lookup_ms: float


class BatchPredictRequest(BaseModel):
    """Vectorized batch inference request (up to 500 trips per call)."""

    trips: list[PredictRequest] = Field(..., min_length=1, max_length=500)


class BatchPredictResponse(BaseModel):
    """Vectorized batch inference response."""

    count: int
    total_latency_ms: float
    predictions: list[PredictResponse]
