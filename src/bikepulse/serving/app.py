"""Сервіс прогнозу тривалості поїздки BikePulse (лекції 5–7)."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import onnxruntime as ort
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter
from sqlalchemy import create_engine, insert

from bikepulse.serving import ab_report, metrics
from bikepulse.serving.journal import Journal, meta, rides
from bikepulse.serving.router import Mode, assign
from bikepulse.serving.stations import Stations

CITY = ZoneInfo("Europe/Kyiv")
MODELS = Path(os.getenv("MODEL_DIR", "models"))
MODE: Mode = TypeAdapter(Mode).validate_python(os.getenv("ROUTING_MODE", "single"))  # описка зупинить запуск
RATIO = float(os.getenv("CANARY_RATIO", "0"))
SALT = os.getenv("HASH_SALT", "bikepulse_v06")
LOG_MODE = os.getenv("LOG_MODE", "queue")
BREAK = os.getenv("BREAK_CHALLENGER") == "1"  # лише для навчальної аварії


class Model:
    """Граф ONNX і його паспорт: версія та ширина інтервалу."""

    def __init__(self, name: str) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.info = json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8"))
        self.session = ort.InferenceSession(str(MODELS / f"{name}.onnx"), opts, providers=["CPUExecutionProvider"])
        self.broken = False
        self.predict(np.zeros((1, 6), dtype=np.float32))  # прогрів до першого користувача
        self.broken = BREAK and name == "challenger"

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        if self.broken:
            raise RuntimeError("навчальна аварія")
        t = time.perf_counter()
        y = float(self.session.run(None, {"x": x})[0].ravel()[0])
        return y, (time.perf_counter() - t) * 1000


class Trip(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    client_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")  # жодних лапок, тегів і невидимих символів
    station_id: int = Field(ge=1, le=5000)
    distance_km: float = Field(ge=0.1, le=30, strict=True)  # strict: true не стане одним кілометром
    temp_c: float = Field(ge=-35, le=50, strict=True)
    start_at: AwareDatetime = Field(ge=datetime(2025, 1, 1, tzinfo=UTC), le=datetime(2035, 1, 1, tzinfo=UTC))


class Eta(BaseModel):
    request_id: str
    eta_min: float
    low_90: float
    high_90: float
    model: str
    features_from: str


class Ride(BaseModel):
    request_id: str
    actual_min: float = Field(ge=1, le=240)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    s = app.state
    s.ready = False
    s.engine = create_engine(os.environ["DATABASE_URL"], pool_size=10, max_overflow=0, pool_timeout=5)
    s.log_engine = create_engine(os.getenv("LOG_URL", os.environ["DATABASE_URL"]), pool_size=10, max_overflow=0)
    s.models = {n: Model(n) for n in (["champion"] if MODE == "single" else ["champion", "challenger"])}
    s.stations, s.journal = Stations(s.engine), Journal(s.log_engine)
    threading.Thread(target=s.stations.run, daemon=True, name="stations").start()
    s.journal.thread.start()
    if s.stations.load():
        meta.create_all(s.log_engine)
    for m in s.models.values():
        metrics.MODEL.labels(m.info["version"]).set(1)
    s.ready = True
    yield
    s.ready = False
    s.stations.stop.set()
    s.journal.close()


app = FastAPI(title="BikePulse ETA", version="0.8.0", lifespan=lifespan)
metrics.install(app)


@app.exception_handler(RequestValidationError)
def refuse(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Кажемо, яке поле погане, але не повторюємо його: NaN у JSON не запишеш, а чужий текст небезпечний."""
    return JSONResponse({"detail": [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]}, 422)


def shadow(row: dict, x: np.ndarray) -> None:
    """Нова модель рахує після відповіді. Її помилка стає рядком журналу, і тільки."""
    try:
        row["shadow_eta_min"], row["shadow_ms"] = app.state.models["challenger"].predict(x)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"[:200]
    app.state.journal.put(row)


@app.get("/health")
def health() -> dict:
    return {"status": "alive"}


@app.get("/ready")
def ready(response: Response) -> dict:
    s = app.state
    if not s.ready:
        raise HTTPException(503, "модель ще завантажується")
    return {"status": "ready", "commit": os.getenv("GIT_SHA", "local"), "mode": MODE, "canary_ratio": RATIO, "log_dropped": s.journal.dropped,
            "models": {n: m.info["version"] for n, m in s.models.items()}}


@app.post("/predict", response_model=Eta)
def predict(trip: Trip, tasks: BackgroundTasks) -> Eta:
    s, local = app.state, trip.start_at.astimezone(CITY)
    if trip.distance_km > (limit := s.models["champion"].info.get("distance_max", 30)):
        raise HTTPException(422, f"Модель знає поїздки до {limit} км")
    is_hub, source = s.stations.get(trip.station_id)
    weekend = local.weekday() >= 5
    x = np.array([[trip.station_id, is_hub, trip.distance_km, local.hour, weekend, trip.temp_c]], dtype=np.float32)
    assigned = served = assign(trip.client_id, MODE, RATIO, SALT)
    error = None
    try:
        y, ms = s.models[assigned].predict(x)
    except Exception as exc:
        if assigned == "champion":
            raise
        error, served = f"{type(exc).__name__}: {exc}"[:200], "champion"  # клієнта рятує чинна модель
        y, ms = s.models["champion"].predict(x)
    half, rid = s.models[served].info["half_width_90"], uuid.uuid4().hex
    row = dict(request_id=rid, client_id=trip.client_id, station_id=trip.station_id, distance_km=trip.distance_km,
               hour=local.hour, is_weekend=int(weekend), temp_c=trip.temp_c, mode=MODE, assigned=assigned, served=served,
               eta_min=y, shadow_eta_min=None, model_ms=ms, shadow_ms=None, features_from=source, error=error)
    metrics.ETA.labels(s.models[served].info["version"]).observe(y)
    metrics.FEATURES.labels(source).inc()
    if MODE == "shadow":
        tasks.add_task(shadow, row, x)
    elif LOG_MODE == "queue":
        s.journal.put(row)
    else:
        tasks.add_task(s.journal.write, row)
    return Eta(request_id=rid, eta_min=round(y, 2), low_90=round(max(1.0, y - half), 2), high_90=round(y + half, 2),
               model=s.models[served].info["version"], features_from=source)


@app.post("/ride-result", status_code=204)
def ride_result(ride: Ride) -> None:
    """Поїздка скінчилася: справжня тривалість потрібна для порівняння моделей."""
    with app.state.log_engine.begin() as conn:
        conn.execute(insert(rides), [ride.model_dump()])


@app.get("/ab-report")
def report() -> dict:
    return ab_report.build(app.state.log_engine, MODE, RATIO)
