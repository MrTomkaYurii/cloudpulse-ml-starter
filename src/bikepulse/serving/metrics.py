"""Що сервіс розповідає про себе Prometheus (лекція 7). Адреса: GET /metrics."""
from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Gauge, Histogram, generate_latest

# Мітки мають короткий перелік значень. client_id сюди ставити не можна: кожен клієнт створив би новий ряд.
REQUESTS = Counter("bikepulse_requests_total", "Скільки запитів прийшло", ["endpoint", "code"])
SECONDS = Histogram("bikepulse_request_seconds", "Скільки чекав користувач", ["endpoint"],
                    buckets=(.0025, .005, .0075, .01, .015, .02, .03, .05, .1, .25, 1))
ETA = Histogram("bikepulse_eta_minutes", "Що саме ми обіцяємо", ["model"], buckets=(5, 10, 15, 20, 25, 30, 40, 50, 60))
FEATURES = Counter("bikepulse_features_total", "Звідки взяли ознаки станції", ["source"])
DROPPED = Gauge("bikepulse_journal_dropped", "Скільки записів журналу втрачено")
MODEL = Gauge("bikepulse_model_info", "Яка модель відповідає", ["version"])


def install(app: FastAPI) -> None:
    for path in ("/predict", "/ride-result"):  # нулі з першої секунди: інакше rate() не помітить першої помилки
        for code in ("200", "422", "500"):
            REQUESTS.labels(path, code)

    @app.middleware("http")
    async def watch(request: Request, call: Callable[[Request], Awaitable[Response]]) -> Response:
        start, code = time.perf_counter(), 500
        try:
            response = await call(request)
            code = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            name = route.path if route else "other"  # чужа адреса теж не має створювати ряд
            REQUESTS.labels(name, str(code)).inc()
            SECONDS.labels(name).observe(time.perf_counter() - start)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        DROPPED.set(app.state.journal.dropped)
        return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
