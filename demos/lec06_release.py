"""Лекція 5, частина 2: репетиція випуску. Тінь, 20% клієнтів, зламана модель і зламаний журнал."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd
from sqlalchemy import create_engine, insert, text

from bikepulse.data import generate_bikepulse_trips
from bikepulse.serving.journal import rides
from bikepulse.training import clean


def riders_trips(clients: int = 3000, per_client: int = 3) -> pd.DataFrame:
    """Поїздки 30 березня. Одні й ті самі люди їздять кілька разів."""
    parts = [generate_bikepulse_trips(14_400, seed=100 + i) for i in range(clients * per_client // 400 + 1)]
    df = clean(pd.concat([p[p["pickup_ts"] >= "2026-03-30"] for p in parts]), max_bad=0.1).iloc[: clients * per_client].reset_index(drop=True)
    df["client_id"] = [f"rider_{i % clients}" for i in range(len(df))]
    return df


def server(port: int, **env: str) -> subprocess.Popen:
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "bikepulse.serving.app:app", "--port", str(port), "--log-level", "critical"],
                         env={**os.environ, **env})
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/ready", timeout=1).status_code == 200:
                return p
        except httpx.HTTPError:
            time.sleep(0.2)
    raise RuntimeError("сервіс не піднявся")


def replay(port: int, df: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Програє поїздки через справжній HTTP і повертає статистику відповідей."""
    codes, models, results = [], [], []

    def one(row) -> None:
        body = {"client_id": row.client_id, "station_id": int(row.station_id), "distance_km": float(row.distance_km),
                "temp_c": float(row.temp_c), "start_at": row.pickup_ts.tz_localize("Europe/Kyiv").isoformat()}
        r = http.post("/predict", json=body)
        codes.append(r.status_code)
        if r.status_code == 200:
            models.append(r.json()["model"])
            results.append({"request_id": r.json()["request_id"], "actual_min": float(row.duration_min)})

    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20) as http, ThreadPoolExecutor(8) as pool:
        list(pool.map(one, df.itertuples()))
    return {"200": codes.count(200), "інші": len(codes) - codes.count(200), "моделі": dict(Counter(models))}, results


def stage(title: str, df: pd.DataFrame, port: int, damage: str = "", **env: str) -> dict:
    db = Path(f"/tmp/release_{port}.db")
    db.unlink(missing_ok=True)
    env = {"LOG_URL": f"sqlite:///{db}", **env}
    p = server(port, **env)
    try:
        t = time.perf_counter()
        got, results = replay(port, df)
        time.sleep(1.0)  # черга дописує журнал
        with create_engine(env["LOG_URL"]).begin() as conn:  # увечері прийшли справжні тривалості
            conn.execute(insert(rides), results)
            if damage:
                conn.execute(text(damage))
        rep = httpx.get(f"http://127.0.0.1:{port}/ab-report", timeout=20).json()
    finally:
        p.terminate()
        p.wait(15)
    print(f"\n== {title} ({time.perf_counter() - t:.0f} с)\n   відповіді: {got}")
    for k, v in rep.items():
        print(f"   {k}: {v}")
    return rep


def main() -> None:
    df = riders_trips(3000, 1)
    canary = {"ROUTING_MODE": "canary", "CANARY_RATIO": "0.2"}
    jobs = [
        lambda: stage("1. Тінь: нова модель рахує, клієнт її не бачить", df.head(1500), 8301, ROUTING_MODE="shadow"),
        lambda: stage("2. Тінь, а нова модель падає на кожному запиті", df.head(300), 8302, ROUTING_MODE="shadow", BREAK_CHALLENGER="1"),
        lambda: stage("3. Випуск на 20% клієнтів", df, 8303, **canary),
        lambda: stage("4. Те саме, але журнал губить 15% записів нової моделі", df, 8304, **canary,
                      damage="DELETE FROM prediction_log WHERE assigned = 'challenger' AND abs(random()) % 100 < 15"),
        lambda: stage("5. Випуск, а нова модель падає", df.head(300), 8305, BREAK_CHALLENGER="1", **canary),
    ]
    for job in jobs:
        job()


if __name__ == "__main__":
    main()
