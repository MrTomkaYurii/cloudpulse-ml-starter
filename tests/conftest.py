"""Спільне для рівнів 3 і 4: справжня модель із models/ і справжній сервіс."""
import importlib
import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

MODELS = Path(os.getenv("MODEL_DIR", "models")).resolve()
TRIP = {"client_id": "rider_1", "station_id": 9, "distance_km": 2.0, "temp_c": 18, "start_at": "2026-03-30T14:15:00+03:00"}


@pytest.fixture(scope="session")
def api(tmp_path_factory):
    url = f"sqlite:///{tmp_path_factory.mktemp('db')}/s.db"
    with create_engine(url).begin() as c:
        c.execute(text("CREATE TABLE station_online_features (station_id INTEGER, is_hub BOOLEAN)"))
        c.execute(text("INSERT INTO station_online_features VALUES (1, 1), (9, 0)"))
    with pytest.MonkeyPatch.context() as mp:
        for k, v in {"MODEL_DIR": str(MODELS), "DATABASE_URL": url, "LOG_URL": url, "ROUTING_MODE": "single"}.items():
            mp.setenv(k, v)
        import bikepulse.serving.app as module

        # raise_server_exceptions=False: бачимо код 500 так, як його бачить користувач
        with TestClient(importlib.reload(module).app, raise_server_exceptions=False) as client:
            yield client


@pytest.fixture(scope="session")
def ask(api):
    """ask(distance_km=5) повертає прогноз у хвилинах, усе інше звичайне."""
    def call(**change) -> float:
        r = api.post("/predict", json={**TRIP, **change})
        assert r.status_code == 200, r.text
        return r.json()["eta_min"]
    return call


@pytest.fixture(scope="session")
def model():
    from bikepulse.onnx_export import open_session

    session = open_session(MODELS / "champion.onnx")
    return lambda x: session.run(None, {"x": np.asarray(x, dtype=np.float32)})[0].ravel()


@pytest.fixture(scope="session")
def limit_km() -> float:
    """До якої відстані модель бачила поїздки. У старих паспортах цього немає: тоді межа зі схеми, 30 км."""
    return json.loads((MODELS / "champion.json").read_text(encoding="utf-8")).get("distance_max", 30.0)


@pytest.fixture(scope="session")
def exam():
    """Останні три дні: ознаки, справжній час і групи поїздок."""
    from bikepulse.training import ALL, TARGET, clean, load_trips, split

    run = date.fromisoformat(json.loads((MODELS / "champion.json").read_text(encoding="utf-8"))["run_date"])
    t = split(clean(load_trips(run)), run)[1]
    groups = {"ніч": t.hour < 6, "ранок": t.hour.between(8, 10), "вечір": t.hour.between(17, 19), "вихідні": t.is_weekend == 1,
              "хаби": t.is_hub == 1, "до 2 км": t.distance_km < 2, "понад 8 км": t.distance_km > 8}
    return t[ALL].to_numpy(dtype=np.float32), t[TARGET].to_numpy(), {k: v.to_numpy() for k, v in groups.items()}
