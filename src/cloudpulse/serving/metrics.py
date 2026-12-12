"""Prometheus RED & ML telemetry instrumentation for CloudPulse FastAPI (v0.8)."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS_TOTAL = Counter(
    "cloudpulse_requests_total",
    "Total inference requests served",
    ["endpoint", "model_alias", "status"],
)
REQUEST_LATENCY_SEC = Histogram(
    "cloudpulse_request_latency_seconds",
    "End-to-end inference latency in seconds",
    ["model_alias"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
PREDICTED_ETA_MIN = Histogram(
    "cloudpulse_predicted_eta_minutes",
    "Distribution of predicted ETA values (minutes)",
    ["model_alias"],
    buckets=(2, 5, 10, 15, 20, 30, 45, 60, 90, 120),
)
CONFORMAL_WIDTH_MIN = Histogram(
    "cloudpulse_conformal_interval_width_minutes",
    "Distribution of 90% Split Conformal interval widths (minutes)",
    buckets=(2, 5, 8, 12, 16, 20, 30, 50),
)


def observe_prediction(
    endpoint: str,
    model_alias: str,
    latency_ms: float,
    eta_minutes: float,
    interval_width: float,
    status: str = "200",
) -> None:
    """Record RED & ML quality metrics for a single prediction."""
    REQUESTS_TOTAL.labels(endpoint=endpoint, model_alias=model_alias, status=status).inc()
    REQUEST_LATENCY_SEC.labels(model_alias=model_alias).observe(latency_ms / 1000.0)
    PREDICTED_ETA_MIN.labels(model_alias=model_alias).observe(eta_minutes)
    CONFORMAL_WIDTH_MIN.observe(interval_width)


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Serialize Prometheus exposition format payload."""
    return generate_latest(), CONTENT_TYPE_LATEST
