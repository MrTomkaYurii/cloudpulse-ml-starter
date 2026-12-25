"""Сервіс, журнал і випуск (лекція 5)."""
import importlib
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from bikepulse.data import generate_bikepulse_trips
from bikepulse.onnx_export import export, max_difference, open_session
from bikepulse.serving.ab_report import check_srm
from bikepulse.serving.router import assign, sticky_bucket
from bikepulse.training import ALL, clean, fit

TRIP = {"client_id": "rider_1", "station_id": 1, "distance_km": 3.2, "temp_c": 12, "start_at": "2026-03-30T08:15:00+03:00"}


@pytest.fixture(scope="session")
def models(tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    df = clean(generate_bikepulse_trips(3000))
    for name, trees in (("champion", 40), ("challenger", 60)):
        m = fit(df, ALL, {"n_estimators": trees, "num_leaves": 7})
        export(m, df[ALL].to_numpy(dtype=np.float32), out / f"{name}.onnx", {"version": name, "half_width_90": 3.0})
    return out


@pytest.fixture
def service(models, tmp_path, monkeypatch):
    """Повертає функцію, яка піднімає сервіс із потрібними змінними середовища."""
    def start(stations: bool = True, **env):
        url = f"sqlite:///{tmp_path}/s.db"
        with create_engine(url).begin() as c:
            if stations:
                c.execute(text("CREATE TABLE station_online_features (station_id INTEGER, is_hub BOOLEAN)"))
                c.execute(text("INSERT INTO station_online_features VALUES (1, 1), (9, 0)"))
        for k, v in {"MODEL_DIR": str(models), "DATABASE_URL": url, "LOG_URL": url, **env}.items():
            monkeypatch.setenv(k, v)
        import bikepulse.serving.app as module
        return TestClient(importlib.reload(module).app), url
    return start


def rows(url: str, sql: str) -> list:
    with create_engine(url).connect() as c:
        return c.execute(text(sql)).all()


def test_onnx_same_numbers(models):
    df = clean(generate_bikepulse_trips(3000))
    m = fit(df, ALL, {"n_estimators": 40, "num_leaves": 7})
    assert max_difference(m, open_session(models / "champion.onnx"), df[ALL].to_numpy(dtype=np.float32)) < 1e-3
    assert len(json.loads((models / "champion.json").read_text(encoding="utf-8"))["sha256"]) == 64


def test_export_refuses_different_model(tmp_path):
    df = clean(generate_bikepulse_trips(1000))
    m = fit(df, ALL, {"n_estimators": 10})
    with pytest.raises(ValueError, match="розійшлися"):
        export(m, df[ALL].to_numpy(dtype=np.float32), tmp_path / "m.onnx", {}, tolerance=0.0)
    assert not list(tmp_path.iterdir())  # нічого не лишаємо


@pytest.mark.parametrize("bad", [{"distance_km": -1}, {"distance_km": 3200}, {"start_at": "2026-03-30T08:15:00"}, {"speed": 1}])
def test_bad_input_is_422(service, bad):
    client, _ = service()
    with client as c:
        assert c.post("/predict", json={**TRIP, **bad}).status_code == 422


def test_time_zone_does_not_matter(service):
    client, _ = service()
    with client as c:
        a, b = (c.post("/predict", json={**TRIP, "start_at": t}).json()["eta_min"] for t in ("2026-03-30T08:15:00+03:00", "2026-03-30T05:15:00Z"))
    assert a == b


def test_journal_is_written_before_exit(service):
    client, url = service()
    with client as c:
        for _ in range(30):
            c.post("/predict", json=TRIP)
    assert rows(url, "SELECT count(*) FROM prediction_log")[0][0] == 30


def test_works_without_station_table(service):
    client, _ = service(stations=False)
    with client as c:
        r = c.post("/predict", json=TRIP)
        assert r.status_code == 200 and r.json()["features_from"] == "default"


def test_shadow_failure_is_invisible(service):
    client, url = service(ROUTING_MODE="shadow", BREAK_CHALLENGER="1")
    with client as c:
        assert c.post("/predict", json=TRIP).json()["model"] == "champion"
        time.sleep(0.3)
    assert "навчальна аварія" in rows(url, "SELECT error FROM prediction_log")[0][0]


def test_canary_failure_falls_back(service):
    client, url = service(ROUTING_MODE="canary", CANARY_RATIO="1", BREAK_CHALLENGER="1")
    with client as c:
        assert c.post("/predict", json=TRIP).status_code == 200
    assert rows(url, "SELECT assigned, served FROM prediction_log") == [("challenger", "champion")]


def test_bucket_is_sticky_and_monotone():
    ids = [f"rider_{i}" for i in range(5000)]
    small, big = ({c for c in ids if assign(c, "canary", r, "s") == "challenger"} for r in (0.1, 0.3))
    assert small < big and sticky_bucket("a", "s") == sticky_bucket("a", "s") != sticky_bucket("a", "t")
    assert assign("rider_1", "shadow", 1.0, "s") == "champion"


def test_srm():
    assert not check_srm(805, 195, 0.2)["broken"] and check_srm(805, 195, 0.2)["chi2"] == 0.156
    assert check_srm(8029, 1675, 0.2)["broken"]
    assert not check_srm(1000, 0, 0.0)["checked"]
