"""Сервіс прогнозів. Працює правильно, але під навантаженням повільно. Знайдіть, чому."""

import parts
from fastapi import BackgroundTasks, FastAPI
from pydantic import BaseModel

app = FastAPI()
MODEL = parts.load_model()


class Request(BaseModel):
    request_id: str
    zones: list[int]
    distances: list[float]


def zone_value(zone: int) -> float:
    return parts.fetch_zones([zone])[zone]


@app.post("/predict")
def predict(req: Request, tasks: BackgroundTasks) -> dict[str, list[float]]:
    values = [zone_value(z) for z in req.zones]
    eta = parts.predict(MODEL, req.distances, values)
    tasks.add_task(parts.write_log, req.request_id)
    return {"eta": eta}
