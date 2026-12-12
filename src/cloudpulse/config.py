"""Typed configuration models powered by Pydantic & YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DataConfig(BaseModel):
    """Data ingestion, filtering, and directory configuration."""

    train_month: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    val_month: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    sample_size: int | None = Field(default=100_000, ge=1_000)
    min_duration_min: float = Field(default=1.0, gt=0.0)
    max_duration_min: float = Field(default=120.0, gt=1.0)
    min_distance_miles: float = Field(default=0.1, gt=0.0)
    max_distance_miles: float = Field(default=100.0, gt=0.1)
    raw_dir: Path = Path("data/raw")
    artifacts_dir: Path = Path("artifacts")

    @field_validator("max_duration_min")
    @classmethod
    def validate_duration_bounds(cls, v: float, info: Any) -> float:
        # TODO 1 (Lab01): Реалізуйте валідацію меж тривалості поїздки (min < max).
        raise NotImplementedError("TODO 1 (Lab01): Реалізуйте валідацію меж тривалості поїздки (min < max).")


class ModelConfig(BaseModel):
    """Baseline model hyperparameters."""

    type: Literal["lightgbm", "ridge"] = "lightgbm"
    params: dict[str, Any] = Field(default_factory=dict)


class AppConfig(BaseSettings):
    """Top-level CloudPulse application configuration."""

    model_config = SettingsConfigDict(
        env_prefix="CLOUDPULSE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_name: str = "cloudpulse"
    seed: int = Field(default=42, ge=0)
    data: DataConfig
    model: ModelConfig = Field(default_factory=ModelConfig)


def load_config(config_path: str | Path) -> AppConfig:
    """Load and validate a YAML configuration file into AppConfig."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in YAML config, got {type(raw).__name__}")
    return AppConfig(**raw)
