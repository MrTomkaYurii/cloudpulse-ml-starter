"""Сервіс прогнозів. Працює правильно, але під навантаженням повільно. Знайдіть, чому."""

import time

import parts
from fastapi import BackgroundTasks, FastAPI
from pydantic import BaseModel

app = FastAPI()
MODEL = parts.load_model()
CACHE: dict[tuple, dict[int, float]] = {}


class Request(BaseModel):
    request_id: str
    zones: list[int]
    distances: list[float]


def zone_values(zones: list[int]) -> list[float]:
    now = time.monotonic()
    key = (round(now, 3), *zones)
    if key not in CACHE:
        CACHE[key] = parts.fetch_zones(zones)
    return [CACHE[key][z] for z in zones]


@app.post("/predict")
def predict(req: Request, tasks: BackgroundTasks) -> dict[str, list[float]]:
    values = zone_values(req.zones)
    eta = parts.predict(MODEL, req.distances, values)
    tasks.add_task(parts.write_log, req.request_id)
    return {"eta": eta}
