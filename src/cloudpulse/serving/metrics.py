"""Prometheus RED & ML telemetry instrumentation for CloudPulse FastAPI (v0.8)."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

# TODO (Lab08): оголосіть метрики (імена перевіряють тести та панель Grafana):
#   cloudpulse_requests_total                    Counter, мітки endpoint, model_alias, status
#   cloudpulse_request_latency_seconds           Histogram, мітка model_alias
#   cloudpulse_predicted_eta_minutes             Histogram, мітка model_alias
#   cloudpulse_conformal_interval_width_minutes  Histogram


def observe_prediction(
    endpoint: str,
    model_alias: str,
    latency_ms: float,
    eta_minutes: float,
    interval_width: float,
    status: str = "200",
) -> None:
    """Record RED & ML quality metrics for a single prediction."""
    # TODO (Lab08): запис RED та ML метрик
    raise NotImplementedError("TODO (Lab08): запис RED та ML метрик")


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Serialize Prometheus exposition format payload."""
    # TODO (Lab08): віддати метрики у форматі Prometheus
    raise NotImplementedError("TODO (Lab08): віддати метрики у форматі Prometheus")
