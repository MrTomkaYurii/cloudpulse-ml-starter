"""Data Contract Validator with Quarantine/Dead-Letter Parquet and Circuit Breaker (v0.2)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import polars as pl
from loguru import logger

from cloudpulse.data.contracts import CleanTripContract

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class DataContractViolationError(RuntimeError):
    """Raised when rejected row ratio exceeds the configured Circuit Breaker threshold."""


@dataclass(frozen=True)
class ValidationReport:
    """Summary of Data Contract enforcement and Quarantine breakdown."""

    dataset_name: str
    total_rows: int
    valid_rows: int
    rejected_rows: int
    reject_ratio: float
    max_reject_ratio: float
    circuit_breaker_tripped: bool
    reason_counts: dict[str, int]


def validate_and_quarantine(
    df_raw: pl.DataFrame,
    dataset_name: str,
    quarantine_dir: Path,
    min_duration_min: float = 1.0,
    max_duration_min: float = 120.0,
    min_distance_miles: float = 0.1,
    max_distance_miles: float = 100.0,
    max_speed_mph: float = 100.0,
    max_reject_ratio: float = 0.15,
    figures_dir: Path | None = None,
) -> tuple[pl.DataFrame, ValidationReport]:
    """Validate trips against CleanTripContract, quarantine bad rows, and enforce Circuit Breaker."""
    if df_raw.height == 0:
        raise DataContractViolationError(f"Dataset '{dataset_name}' is empty (0 rows).")

    enriched = df_raw.with_columns(
        ((pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds() / 60.0).alias(
            "duration_min"
        ),
        pl.col("passenger_count").fill_null(1.0).cast(pl.Float64),
        pl.col("PULocationID").cast(pl.Int64),
        pl.col("DOLocationID").cast(pl.Int64),
        pl.col("trip_distance").cast(pl.Float64),
    ).with_columns(
        pl.when(pl.col("duration_min") > 0)
        .then(pl.col("trip_distance") / (pl.col("duration_min") / 60.0))
        .otherwise(-1.0)
        .alias("speed_mph")
    )

    reason_expr = (
        pl.when(pl.col("PULocationID").is_null() | pl.col("DOLocationID").is_null())
        .then(pl.lit("null_location"))
        .when(
            (pl.col("PULocationID") < 1)
            | (pl.col("PULocationID") > 265)
            | (pl.col("DOLocationID") < 1)
            | (pl.col("DOLocationID") > 265)
        )
        .then(pl.lit("invalid_zone_id"))
        .when(pl.col("duration_min") < min_duration_min)
        .then(pl.lit("duration_too_short"))
        .when(pl.col("duration_min") > max_duration_min)
        .then(pl.lit("duration_too_long"))
        .when(pl.col("trip_distance") < min_distance_miles)
        .then(pl.lit("distance_too_short"))
        .when(pl.col("trip_distance") > max_distance_miles)
        .then(pl.lit("distance_too_long"))
        .when((pl.col("speed_mph") <= 0.0) | (pl.col("speed_mph") > max_speed_mph))
        .then(pl.lit("impossible_speed"))
        .when((pl.col("passenger_count") < 0.0) | (pl.col("passenger_count") > 9.0))
        .then(pl.lit("invalid_passengers"))
        .otherwise(pl.lit("valid"))
        .alias("reject_reason")
    )

    tagged = enriched.with_columns(reason_expr)
    df_valid = tagged.filter(pl.col("reject_reason") == "valid").drop("reject_reason")
    df_rejected = tagged.filter(pl.col("reject_reason") != "valid")

    total = tagged.height
    n_valid = df_valid.height
    n_rej = df_rejected.height
    reject_ratio = round(n_rej / total, 5)
    tripped = reject_ratio > max_reject_ratio

    reason_df = df_rejected.group_by("reject_reason").agg(pl.len().alias("cnt"))
    reason_counts = {str(row["reject_reason"]): int(row["cnt"]) for row in reason_df.to_dicts()}

    quarantine_dir.mkdir(parents=True, exist_ok=True)
    if n_rej > 0:
        q_path = quarantine_dir / f"{dataset_name}_rejected.parquet"
        df_rejected.write_parquet(q_path)
        logger.warning("Quarantined {:,} rows ({:.2%}) -> {}", n_rej, reject_ratio, q_path)

    report = ValidationReport(
        dataset_name=dataset_name,
        total_rows=total,
        valid_rows=n_valid,
        rejected_rows=n_rej,
        reject_ratio=reject_ratio,
        max_reject_ratio=max_reject_ratio,
        circuit_breaker_tripped=tripped,
        reason_counts=reason_counts,
    )
    rep_path = quarantine_dir / f"{dataset_name}_validation_report.json"
    rep_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    if figures_dir is not None and reason_counts:
        _plot_quarantine_breakdown(report, figures_dir / "v02_quarantine_breakdown.png")

    if tripped:
        raise DataContractViolationError(
            f"Circuit Breaker TRIPPED on '{dataset_name}': "
            f"reject_ratio={reject_ratio:.2%} > max_reject_ratio={max_reject_ratio:.2%}"
        )

    # Formal Pandera schema verification on surviving valid rows
    validated = CleanTripContract.validate(df_valid)
    logger.info(
        "Pandera Data Contract PASSED for '{}': {:,} valid / {:,} total",
        dataset_name,
        n_valid,
        total,
    )
    return validated, report


def _plot_quarantine_breakdown(report: ValidationReport, out_path: Path) -> None:
    """Render horizontal bar chart of quarantined rows by rejection reason."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(report.reason_counts.items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    counts = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=140)
    bars = ax.barh(labels, counts, color="#ea580c", alpha=0.88)
    ax.set_title(
        f"Quarantine Breakdown — {report.dataset_name} "
        f"(Rejected: {report.rejected_rows:,} / {report.total_rows:,} = {report.reject_ratio:.2%})",
        fontweight="bold",
    )
    ax.set_xlabel("Rejected Rows")
    ax.grid(axis="x", ls="--", alpha=0.4)
    for bar, cnt in zip(bars, counts, strict=True):
        ax.text(
            bar.get_width() + max(counts) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,}",
            va="center",
        )
    ax.set_xlim(0, max(counts) * 1.18)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
