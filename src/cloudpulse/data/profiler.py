"""Full-month NYC TLC Data Quality Profiler and exploratory visual diagnostics."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl
from loguru import logger

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AIRPORT_ZONES = (132, 138)  # JFK (132), LaGuardia (138)


@dataclass(frozen=True)
class DataProfileReport:
    """Comprehensive data quality profile for a full monthly Parquet dataset."""

    month_file: str
    total_rows: int
    valid_rows: int
    valid_ratio_pct: float
    null_passenger_rows: int
    non_positive_duration_rows: int
    extreme_duration_gt_120_rows: int
    non_positive_distance_rows: int
    impossible_speed_gt_100mph_rows: int
    unique_pu_zones: int
    airport_trip_share_pct: float
    median_duration_min: float
    p95_duration_min: float
    median_distance_miles: float


def profile_parquet(parquet_path: Path, figures_dir: Path | None = None) -> DataProfileReport:
    """Compute full-dataset data quality diagnostics using Polars LazyFrame and save 4-panel PNG."""
    needed = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "passenger_count",
        "trip_distance",
        "PULocationID",
        "DOLocationID",
    ]
    df = (
        pl.scan_parquet(parquet_path)
        .select(needed)
        .with_columns(
            (
                (
                    pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")
                ).dt.total_seconds()
                / 60.0
            ).alias("duration_min"),
            pl.col("tpep_pickup_datetime").dt.hour().alias("pickup_hour"),
        )
        .with_columns(
            pl.when(pl.col("duration_min") > 0)
            .then(pl.col("trip_distance") / (pl.col("duration_min") / 60.0))
            .otherwise(None)
            .alias("speed_mph")
        )
        .collect()
    )

    total = df.height
    if total == 0:
        raise ValueError(f"Empty Parquet dataset: {parquet_path}")

    null_pass = int(df["passenger_count"].null_count())
    non_pos_dur = int(df.filter(pl.col("duration_min") <= 0).height)
    ext_dur = int(df.filter(pl.col("duration_min") > 120).height)
    non_pos_dist = int(df.filter(pl.col("trip_distance") <= 0).height)
    imp_speed = int(df.filter(pl.col("speed_mph") > 100.0).height)

    valid = df.filter(
        (pl.col("duration_min") >= 1.0)
        & (pl.col("duration_min") <= 120.0)
        & (pl.col("trip_distance") >= 0.1)
        & (pl.col("trip_distance") <= 100.0)
        & ((pl.col("speed_mph") <= 100.0) | pl.col("speed_mph").is_null())
        & pl.col("PULocationID").is_not_null()
        & pl.col("DOLocationID").is_not_null()
    )

    n_valid = valid.height
    airport_cnt = int(
        valid.filter(
            pl.col("PULocationID").is_in(AIRPORT_ZONES)
            | pl.col("DOLocationID").is_in(AIRPORT_ZONES)
        ).height
    )
    unique_pu = int(valid["PULocationID"].n_unique())
    dur_np = valid["duration_min"].to_numpy()
    dist_np = valid["trip_distance"].to_numpy()
    med_dur = float(np.median(dur_np)) if n_valid > 0 else 0.0
    p95_dur = float(np.percentile(dur_np, 95)) if n_valid > 0 else 0.0
    med_dist = float(np.median(dist_np)) if n_valid > 0 else 0.0

    report = DataProfileReport(
        month_file=parquet_path.name,
        total_rows=total,
        valid_rows=n_valid,
        valid_ratio_pct=round(100.0 * n_valid / total, 2),
        null_passenger_rows=null_pass,
        non_positive_duration_rows=non_pos_dur,
        extreme_duration_gt_120_rows=ext_dur,
        non_positive_distance_rows=non_pos_dist,
        impossible_speed_gt_100mph_rows=imp_speed,
        unique_pu_zones=unique_pu,
        airport_trip_share_pct=round(100.0 * airport_cnt / max(n_valid, 1), 2),
        median_duration_min=round(med_dur, 2),
        p95_duration_min=round(p95_dur, 2),
        median_distance_miles=round(med_dist, 2),
    )

    if figures_dir is not None and n_valid > 0:
        _plot_data_profile(valid, report, figures_dir / "v01_data_profile.png")

    logger.info(
        "Profiled {}: total={:,}, valid={:,} ({:.2f}%), impossible_speed={:,}",
        report.month_file,
        report.total_rows,
        report.valid_rows,
        report.valid_ratio_pct,
        report.impossible_speed_gt_100mph_rows,
    )
    return report


def _plot_data_profile(valid: pl.DataFrame, report: DataProfileReport, out_path: Path) -> None:
    """Render a 4-panel diagnostic figure for the monthly dataset."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)
    fig.suptitle(
        f"CloudPulse Data Profile — {report.month_file} "
        f"(Valid: {report.valid_rows:,} / {report.total_rows:,} = {report.valid_ratio_pct:.1f}%)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Duration distribution
    dur_vals = valid["duration_min"].sample(n=min(100_000, valid.height), seed=42).to_numpy()
    axes[0, 0].hist(dur_vals, bins=60, color="#2563eb", alpha=0.82, edgecolor="white")
    axes[0, 0].axvline(report.median_duration_min, color="#dc2626", ls="--", label="Median")
    axes[0, 0].axvline(report.p95_duration_min, color="#d97706", ls=":", label="P95")
    axes[0, 0].set_title("Trip Duration Distribution (min)")
    axes[0, 0].set_xlabel("Duration (min)")
    axes[0, 0].set_ylabel("Trips (sampled)")
    axes[0, 0].legend()

    # Panel 2: Distance distribution (clipped at 25 miles for readability)
    dist_vals = np.clip(
        valid["trip_distance"].sample(n=min(100_000, valid.height), seed=42).to_numpy(), 0, 25
    )
    axes[0, 1].hist(dist_vals, bins=50, color="#0d9488", alpha=0.82, edgecolor="white")
    axes[0, 1].set_title("Trip Distance Distribution (clipped at 25 mi)")
    axes[0, 1].set_xlabel("Distance (miles)")
    axes[0, 1].set_ylabel("Trips (sampled)")

    # Panel 3: Hourly demand & median ETA
    hourly = (
        valid.group_by("pickup_hour")
        .agg(
            pl.len().alias("trips"),
            pl.col("duration_min").median().alias("median_eta"),
        )
        .sort("pickup_hour")
    )
    ax3 = axes[1, 0]
    ax3.bar(hourly["pickup_hour"], hourly["trips"] / 1000.0, color="#93c5fd", label="Trips (k)")
    ax3.set_xlabel("Pickup Hour (0–23)")
    ax3.set_ylabel("Trips (thousands)", color="#1d4ed8")
    ax3_twin = ax3.twinx()
    ax3_twin.plot(
        hourly["pickup_hour"],
        hourly["median_eta"],
        color="#dc2626",
        marker="o",
        lw=2,
        label="Median ETA (min)",
    )
    ax3_twin.set_ylabel("Median ETA (min)", color="#dc2626")
    ax3.set_title("Hourly Demand vs Median ETA")

    # Panel 4: Top 10 Pickup Zones
    top_zones = (
        valid.group_by("PULocationID")
        .agg(pl.len().alias("trips"))
        .sort("trips", descending=True)
        .head(10)
    )
    zone_labels = [f"Zone {z}" for z in top_zones["PULocationID"].to_list()]
    axes[1, 1].barh(
        zone_labels[::-1], (top_zones["trips"] / 1000.0).to_list()[::-1], color="#7c3aed"
    )
    axes[1, 1].set_title("Top-10 Pickup Zones (Demand)")
    axes[1, 1].set_xlabel("Trips (thousands)")

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_profile_json(report: DataProfileReport, out_path: Path) -> Path:
    """Persist data profile report as JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(asdict(report), fh, indent=2)
    return out_path
