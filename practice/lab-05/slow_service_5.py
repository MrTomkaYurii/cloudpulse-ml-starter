"""Сервіс прогнозів. Працює правильно, але під навантаженням повільно. Знайдіть, чому."""

import threading
import time

import parts
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
MODEL = parts.load_model()
CACHE: dict[int, tuple[float, float]] = {}
TTL = 60.0
LOCK = threading.Lock()


class Request(BaseModel):
    request_id: str
    zones: list[int]
    distances: list[float]


def zone_values(zones: list[int]) -> list[float]:
    now = time.monotonic()
    missing = [z for z in set(zones) if z not in CACHE or now - CACHE[z][0] > TTL]
    if missing:
        for z, v in parts.fetch_zones(missing).items():
            CACHE[z] = (now, v)
    return [CACHE[z][1] for z in zones]


@app.post("/predict")
def predict(req: Request) -> dict[str, list[float]]:
    with LOCK:  # щоб запити не заважали один одному
        values = zone_values(req.zones)
        eta = parts.predict(MODEL, req.distances, values)
        parts.write_log(req.request_id)
    return {"eta": eta}
