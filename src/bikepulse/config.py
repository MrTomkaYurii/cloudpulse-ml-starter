"""Fail-Fast typed configuration using Pydantic v2 (Lecture 01)."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class BikeDataConfig(BaseModel):
    n_trips: int = Field(default=12_000, ge=500)
    min_duration_min: float = Field(default=1.0, gt=0.0)
    max_duration_min: float = Field(default=90.0, gt=1.0)
    sla_p95_ms: float = Field(default=10.0, gt=0.5)
    seed: int = Field(default=42, ge=0)

    @field_validator("max_duration_min")
    @classmethod
    def check_bounds(cls, v: float, info: Any) -> float:
        min_d = info.data.get("min_duration_min", 1.0)
        if v <= min_d:
            raise ValueError(f"max_duration_min ({v}) must be > min_duration_min ({min_d})")
        return v
