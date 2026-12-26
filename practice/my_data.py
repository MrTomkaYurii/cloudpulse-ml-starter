"""Дані за вашим паспортом: завантажити місяць, очистити, виділити свій район.

    from my_data import cluster_mask, load_month, passport
    p = passport()
    df = load_month(p["train_month"])      # перший раз завантажує близько 50 МБ
    mine = cluster_mask(df)                # True для поїздок, що починаються у вашому районі
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cloudpulse.config import DataConfig
from cloudpulse.data.loader import download_month_parquet, load_and_clean_trips

sys.path.insert(0, str(Path(__file__).parent))
from passport import load_passport  # noqa: E402


def passport() -> dict[str, Any]:
    return load_passport(Path(__file__).with_name("passport.json"))


def load_month(month: str, rows: int = 60_000) -> pl.DataFrame:
    """Очищені поїздки саме цього місяця, випадкові rows рядків, упорядковані за часом."""
    cfg = DataConfig(train_month=month, val_month=month, sample_size=rows)
    df = load_and_clean_trips(download_month_parquet(month, cfg.raw_dir), cfg, seed=int(passport()["seed"]))
    return df.filter(pl.col("tpep_pickup_datetime").dt.strftime("%Y-%m") == month)


def cluster_mask(df: pl.DataFrame) -> np.ndarray:
    return np.isin(df["PULocationID"].to_numpy(), passport()["cluster_zones"])
