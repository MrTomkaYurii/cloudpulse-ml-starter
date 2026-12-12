"""Strict chronological 4-way split: Train -> Calibration -> Validation -> Blind OOT Test (v0.3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from cloudpulse.features.pit_pipeline import build_pit_dataframe, extract_pit_matrices


@dataclass(frozen=True)
class TemporalSplits:
    """Strictly non-overlapping chronological splits with causal PIT features."""

    train_df: pl.DataFrame
    cal_df: pl.DataFrame
    val_df: pl.DataFrame
    oot_df: pl.DataFrame
    x_train: np.ndarray
    y_train: np.ndarray
    x_cal: np.ndarray
    y_cal: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_oot: np.ndarray
    y_oot: np.ndarray
    feature_names: list[str]


def build_temporal_splits(
    df_m1: pl.DataFrame,
    df_m2: pl.DataFrame,
    df_m3: pl.DataFrame,
) -> TemporalSplits:
    """Build strictly causal PIT features across 3 consecutive months with zero temporal overlap."""
    m2_sorted = df_m2.sort("tpep_pickup_datetime")
    mid_idx = m2_sorted.height // 2
    df_cal_raw = m2_sorted.slice(0, mid_idx)
    df_val_raw = m2_sorted.slice(mid_idx)

    global_prior = float(np.median(df_m1["duration_min"].to_numpy()))

    combined = pl.concat(
        [
            df_m1.with_columns(pl.lit("train").alias("_split")),
            df_cal_raw.with_columns(pl.lit("cal").alias("_split")),
            df_val_raw.with_columns(pl.lit("val").alias("_split")),
            df_m3.with_columns(pl.lit("oot").alias("_split")),
        ],
        how="diagonal_relaxed",
    )
    pit_all = build_pit_dataframe(combined, global_prior_eta=global_prior)

    tr_df = pit_all.filter(pl.col("_split") == "train").drop("_split")
    ca_df = pit_all.filter(pl.col("_split") == "cal").drop("_split")
    va_df = pit_all.filter(pl.col("_split") == "val").drop("_split")
    oo_df = pit_all.filter(pl.col("_split") == "oot").drop("_split")

    x_tr, y_tr, feat_names = extract_pit_matrices(tr_df)
    x_ca, y_ca, _ = extract_pit_matrices(ca_df)
    x_va, y_va, _ = extract_pit_matrices(va_df)
    x_oo, y_oo, _ = extract_pit_matrices(oo_df)

    return TemporalSplits(
        train_df=tr_df,
        cal_df=ca_df,
        val_df=va_df,
        oot_df=oo_df,
        x_train=x_tr,
        y_train=y_tr,
        x_cal=x_ca,
        y_cal=y_ca,
        x_val=x_va,
        y_val=y_va,
        x_oot=x_oo,
        y_oot=y_oo,
        feature_names=feat_names,
    )
