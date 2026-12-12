"""Unit tests for typed YAML configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from cloudpulse.config import DataConfig, load_config


def test_load_base_config() -> None:
    cfg = load_config(Path("configs/base.yaml"))
    assert cfg.project_name == "cloudpulse"
    assert cfg.seed == 42
    assert cfg.data.train_month == "2024-01"
    assert cfg.data.val_month == "2024-02"


def test_invalid_duration_bounds_rejected() -> None:
    with pytest.raises(ValidationError):
        DataConfig(
            train_month="2024-01",
            val_month="2024-02",
            min_duration_min=50.0,
            max_duration_min=10.0,
        )


def test_missing_config_raises_file_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        load_config(Path("configs/does_not_exist.yaml"))
