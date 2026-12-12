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
    # TODO 1 (Lab02): Реалізуйте Pandera валідацію, Quarantine DLQ та Circuit Breaker.
    raise NotImplementedError("TODO 1 (Lab02): Реалізуйте Pandera валідацію, Quarantine DLQ та Circuit Breaker.")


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
