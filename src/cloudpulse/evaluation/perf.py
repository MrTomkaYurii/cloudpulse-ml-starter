"""System resource (RAM/time) and inference latency profiler (p50/p95/p99, QPS)."""

from __future__ import annotations

import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class StageResourceUsage:
    """Wall-clock time and peak Python heap allocation for a pipeline stage."""

    stage: str
    seconds: float
    peak_ram_mb: float


@dataclass(frozen=True)
class LatencyProfile:
    """Single-request and batch inference latency profile for a trained model."""

    model_name: str
    single_p50_ms: float
    single_p95_ms: float
    single_p99_ms: float
    single_qps: float
    batch256_p95_ms: float
    batch256_throughput_rps: float


def measure_stage(stage: str, fn: Callable[[], Any]) -> tuple[Any, StageResourceUsage]:
    """Execute a callable while tracking wall-clock duration and peak tracemalloc RAM."""
    tracemalloc.start()
    t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    usage = StageResourceUsage(
        stage=stage,
        seconds=round(elapsed, 3),
        peak_ram_mb=round(peak_bytes / (1024 * 1024), 2),
    )
    return result, usage


def benchmark_inference_latency(
    model: Any,
    model_name: str,
    x_sample: np.ndarray,
    n_single_runs: int = 200,
    n_batch_runs: int = 30,
) -> LatencyProfile:
    """Measure single-row (online) and batch-256 inference latency percentiles."""
    # Warm-up
    _ = model.predict(x_sample[:1])
    _ = model.predict(x_sample[: min(256, len(x_sample))])

    single_times_ms: list[float] = []
    n_avail = len(x_sample)
    for i in range(n_single_runs):
        row = x_sample[i % n_avail : (i % n_avail) + 1]
        t0 = time.perf_counter()
        _ = model.predict(row)
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    batch_size = min(256, n_avail)
    batch = x_sample[:batch_size]
    batch_times_ms: list[float] = []
    for _ in range(n_batch_runs):
        t0 = time.perf_counter()
        _ = model.predict(batch)
        batch_times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr_s = np.asarray(single_times_ms)
    arr_b = np.asarray(batch_times_ms)
    mean_s_sec = max(float(arr_s.mean()) / 1000.0, 1e-9)
    mean_b_sec = max(float(arr_b.mean()) / 1000.0, 1e-9)

    return LatencyProfile(
        model_name=model_name,
        single_p50_ms=round(float(np.percentile(arr_s, 50)), 3),
        single_p95_ms=round(float(np.percentile(arr_s, 95)), 3),
        single_p99_ms=round(float(np.percentile(arr_s, 99)), 3),
        single_qps=round(1.0 / mean_s_sec, 1),
        batch256_p95_ms=round(float(np.percentile(arr_b, 95)), 3),
        batch256_throughput_rps=round(batch_size / mean_b_sec, 1),
    )


def plot_accuracy_latency_tradeoff(
    model_names: list[str],
    oot_rmses: list[float],
    p95_latencies_ms: list[float],
    sla_ms: float,
    out_path: Path,
) -> None:
    """Render Accuracy (OOT RMSE) vs Online Latency (p95 ms) Pareto trade-off chart."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=140)
    ax.scatter(p95_latencies_ms, oot_rmses, s=160, color="#2563eb", zorder=4, edgecolor="black")
    ax.axvline(sla_ms, color="#dc2626", ls="--", lw=1.8, label=f"Latency SLA ({sla_ms:.0f} ms)")

    for name, lat, rmse in zip(model_names, p95_latencies_ms, oot_rmses, strict=True):
        ax.annotate(
            f"{name}\n({rmse:.2f}m, {lat:.2f}ms)",
            (lat, rmse),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlabel("Single-Request Inference Latency P95 (ms)  [Lower is better]")
    ax.set_ylabel("Out-of-Time Validation RMSE (min)  [Lower is better]")
    ax.set_title("Model Selection Trade-Off: Accuracy vs Online Latency", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
