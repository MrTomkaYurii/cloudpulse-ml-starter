"""ONNX export for LightGBM models, numerical parity checks, and ONNX Runtime benchmarking (v0.5)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import onnxruntime as ort
from loguru import logger
from onnxmltools.convert import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class ONNXBenchmarkResult:
    """Comparison of Native LightGBM vs ONNX Runtime inference latency and numerical parity."""

    onnx_path: str
    onnx_size_kb: float
    max_abs_diff: float
    mean_abs_diff: float
    native_single_p50_ms: float
    native_single_p95_ms: float
    onnx_single_p50_ms: float
    onnx_single_p95_ms: float
    single_speedup_x: float
    native_batch256_p95_ms: float
    onnx_batch256_p95_ms: float
    batch_speedup_x: float


def export_lightgbm_to_onnx(
    model: Any,
    n_features: int,
    out_path: Path,
) -> Path:
    """Convert trained LightGBM regressor to ONNX format with float32 input signature."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    initial_types = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = convert_lightgbm(model, initial_types=initial_types, target_opset=15)
    out_path.write_bytes(onnx_model.SerializeToString())
    logger.info("Exported ONNX model -> {} ({:.1f} KB)", out_path, out_path.stat().st_size / 1024.0)
    return out_path


def benchmark_onnx_vs_native(
    native_model: Any,
    onnx_path: Path,
    x_sample: np.ndarray,
    n_single: int = 300,
    n_batch: int = 40,
    figures_dir: Path | None = None,
) -> ONNXBenchmarkResult:
    """Verify numerical parity and benchmark Native LightGBM vs ONNX Runtime."""
    x_f32 = np.asarray(x_sample, dtype=np.float32)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    # Numerical parity check on full sample
    y_native = np.asarray(native_model.predict(x_f32), dtype=np.float32).ravel()
    y_onnx = np.asarray(sess.run(None, {input_name: x_f32})[0], dtype=np.float32).ravel()
    abs_diff = np.abs(y_native - y_onnx)
    max_diff = float(abs_diff.max())
    mean_diff = float(abs_diff.mean())

    # Warm-up
    _ = native_model.predict(x_f32[:1])
    _ = sess.run(None, {input_name: x_f32[:1]})

    # Single-row latency
    nat_s, ort_s = [], []
    n_avail = len(x_f32)
    for i in range(n_single):
        row = x_f32[i % n_avail : (i % n_avail) + 1]
        t0 = time.perf_counter()
        _ = native_model.predict(row)
        nat_s.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = sess.run(None, {input_name: row})
        ort_s.append((time.perf_counter() - t0) * 1000.0)

    # Batch-256 latency
    batch = x_f32[: min(256, n_avail)]
    nat_b, ort_b = [], []
    for _ in range(n_batch):
        t0 = time.perf_counter()
        _ = native_model.predict(batch)
        nat_b.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = sess.run(None, {input_name: batch})
        ort_b.append((time.perf_counter() - t0) * 1000.0)

    nat_p50 = float(np.percentile(nat_s, 50))
    nat_p95 = float(np.percentile(nat_s, 95))
    ort_p50 = float(np.percentile(ort_s, 50))
    ort_p95 = float(np.percentile(ort_s, 95))
    nat_b95 = float(np.percentile(nat_b, 95))
    ort_b95 = float(np.percentile(ort_b, 95))

    res = ONNXBenchmarkResult(
        onnx_path=str(onnx_path),
        onnx_size_kb=round(onnx_path.stat().st_size / 1024.0, 1),
        max_abs_diff=round(max_diff, 6),
        mean_abs_diff=round(mean_diff, 6),
        native_single_p50_ms=round(nat_p50, 3),
        native_single_p95_ms=round(nat_p95, 3),
        onnx_single_p50_ms=round(ort_p50, 3),
        onnx_single_p95_ms=round(ort_p95, 3),
        single_speedup_x=round(nat_p95 / max(ort_p95, 1e-6), 2),
        native_batch256_p95_ms=round(nat_b95, 3),
        onnx_batch256_p95_ms=round(ort_b95, 3),
        batch_speedup_x=round(nat_b95 / max(ort_b95, 1e-6), 2),
    )

    if figures_dir is not None:
        _plot_onnx_benchmark(res, figures_dir / "v05_onnx_benchmark.png")

    logger.info(
        "ONNX Benchmark | parity max_diff={:.6f} | single p95: {:.3f}ms -> {:.3f}ms ({:.2f}x speedup)",
        res.max_abs_diff,
        res.native_single_p95_ms,
        res.onnx_single_p95_ms,
        res.single_speedup_x,
    )
    return res


def _plot_onnx_benchmark(res: ONNXBenchmarkResult, out_path: Path) -> None:
    """Render 2-panel Native LightGBM vs ONNX Runtime latency comparison."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=140)

    bars1 = ax1.bar(
        ["Native LightGBM", "ONNX Runtime"],
        [res.native_single_p95_ms, res.onnx_single_p95_ms],
        color=["#f59e0b", "#16a34a"],
    )
    ax1.set_title(f"Single-Request P95 Latency ({res.single_speedup_x:.1f}x Speedup)", fontweight="bold")
    ax1.set_ylabel("Latency P95 (ms)")
    ax1.grid(axis="y", ls="--", alpha=0.4)
    for b in bars1:
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.05,
            f"{b.get_height():.3f} ms",
            ha="center",
            fontweight="bold",
        )

    bars2 = ax2.bar(
        ["Native LightGBM", "ONNX Runtime"],
        [res.native_batch256_p95_ms, res.onnx_batch256_p95_ms],
        color=["#f59e0b", "#2563eb"],
    )
    ax2.set_title(f"Batch-256 P95 Latency ({res.batch_speedup_x:.1f}x Speedup)", fontweight="bold")
    ax2.set_ylabel("Latency P95 (ms)")
    ax2.grid(axis="y", ls="--", alpha=0.4)
    for b in bars2:
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.05,
            f"{b.get_height():.3f} ms",
            ha="center",
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
