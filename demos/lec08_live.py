"""Шістнадцять квітневих діб за п'ять хвилин: справжній сервіс, журнал, перевірка, перенавчання. Доба триває 20 секунд.

python demos/lec08_live.py [скільки діб]      Сервіс слухає порт 7861, числа йдуть у Pushgateway.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from lec08_world import city
from lightgbm import LGBMRegressor
from sqlalchemy import create_engine, text

sys.path.insert(0, "scripts")
from bikepulse.conformal import conformal_quantile
from bikepulse.gates import decide as gates
from bikepulse.monitoring.trigger import Action, decide
from bikepulse.onnx_export import export
from bikepulse.training import ALL, MONOTONE, TARGET, abs_errors, distance_limit, fit, request_p95_ms

DAY = float(os.getenv("DAY_SECONDS", "20"))
GATE = os.getenv("PUSHGATEWAY", "bp-push:9091")
WORK = Path("/tmp/live_models")
PORT = 7861
SMALLEST = int(os.getenv("SMALLEST_SLICE", "30"))
EVENTS: dict[int, tuple[str, dict]] = {4: ("спека", {"heat": 8}), 5: ("спека", {"heat": 8}), 7: ("датчик у Фаренгейтах", {"fahrenheit": True}),
                                       **{d: ("міст закрито", {"bridge": 7}) for d in range(9, 17)}}


def serve() -> subprocess.Popen:
    env = {**os.environ, "MODEL_DIR": str(WORK), "LOG_URL": os.environ["DATABASE_URL"], "ROUTING_MODE": "single"}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "bikepulse.serving.app:app",
                          "--host", "0.0.0.0", "--port", str(PORT), "--log-level", "critical"], env=env)
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/ready", timeout=1).status_code == 200:
                return p
        except httpx.HTTPError:
            time.sleep(0.2)
    raise RuntimeError("сервіс не піднявся")


def ride(http: httpx.Client, trips: pd.DataFrame) -> tuple[float, int]:
    """Рівномірно розкладає поїздки доби на DAY секунд. Повертає частку відмов."""
    start, step, codes = time.perf_counter(), DAY * 0.93 / len(trips), []

    def one(k: int, r) -> None:
        time.sleep(max(0, start + k * step - time.perf_counter()))
        a = http.post("/predict", json={"client_id": f"r{k}", "station_id": int(r.station_id), "distance_km": float(r.distance_km),
                                        "temp_c": float(r.temp_c), "start_at": r.pickup_ts.tz_localize("Europe/Kyiv").isoformat()})
        codes.append(a.status_code)
        if a.status_code == 200:  # велосипед повернули: справжня тривалість
            http.post("/ride-result", json={"request_id": a.json()["request_id"], "actual_min": float(r.duration_min)})

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda q: one(*q), enumerate(trips.itertuples())))
    return codes.count(422) / len(codes), len(codes)


def history(since: datetime) -> pd.DataFrame:
    q = text("""SELECT p.*, r.actual_min AS duration_min, (p.station_id <= 4)::int AS is_hub
                FROM prediction_log p JOIN ride_result r USING (request_id) WHERE p.ts >= :a""")
    with create_engine(os.environ["DATABASE_URL"]).connect() as c:
        return pd.read_sql(q, c, params={"a": since}).sort_values("ts")


def retrain(since: datetime, version: str) -> tuple[bool, str]:
    """Учимося лише на днях після зміни. Кожну п'яту поїздку лишаємо для екзамену."""
    df = history(since)
    k = np.arange(len(df)) % 5
    train, half, exam = df[k < 3], df[k == 3], df[k == 4]
    new: LGBMRegressor = fit(train, ALL, MONOTONE)
    e_old, e_new = np.abs(exam[TARGET] - exam["eta_min"]).to_numpy(), abs_errors(new, exam)
    size = len(new.booster_.model_to_string()) / 1e6
    slices = {"хаби": (exam.is_hub == 1).to_numpy(), "вечір": exam.hour.between(17, 19).to_numpy(),
              "без об'їзду": ~exam.station_id.between(11, 20).to_numpy()}
    slices = {k: g for k, g in slices.items() if g.sum() >= SMALLEST}  # менше: різниця групи буде випадковістю
    d = gates(e_old, e_new, slices, request_p95_ms(new, exam, runs=len(exam) - 40), size)
    note = f"вчили {len(train)} поїздок, похибка {e_old.mean():.2f} → {e_new.mean():.2f} хв, виграш від {d.ci[0]:.2f} до {d.ci[1]:.2f}, p = {d.p_value:.4f}"
    if d.approved:
        meta = {"version": version, "run_date": str(date.today()), "reference_date": "2026-03-29", "features": ALL, "mae": float(e_new.mean()),
                "half_width_90": conformal_quantile(abs_errors(new, half), 0.10), "distance_max": distance_limit(train, 10)}
        for name in ("champion", "challenger"):
            export(new, exam[ALL].to_numpy(dtype=np.float32), WORK / f"{name}.onnx", meta)
    return d.approved, note + ("" if d.approved else f", не пройшли ворота: {', '.join(d.failed)}; групи {({k: round(v, 2) for k, v in d.slice_loss.items()})}, P95 {d.p95_ms:.1f} мс")


def main(days: int = 16) -> None:
    from monitor import measure, push

    os.environ["MODEL_DIR"] = str(WORK)
    shutil.rmtree(WORK, ignore_errors=True)
    shutil.copytree("models", WORK)
    p, windows, stamps, last, failed, changed = serve(), [], [], -99, False, None
    log, version = [], 4
    print(f"{'доба':14}{'подія':22}{'PSI':>6}{'AUC':>6}{'відмов':>8}{'похибка':>9}{'у межах':>9}  рішення", flush=True)
    try:
        for d in range(int(os.getenv("FIRST_DAY", "1")), days + 1):
            day = date(2026, 4, 5) + timedelta(days=d)
            name, change = EVENTS.get(d, ("", {}))
            a = datetime.now(UTC)
            t0 = time.perf_counter()
            stamps.append(a)
            with httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=20) as http:
                refused, _ = ride(http, city(str(day), 1, seed=100 + d, **change))
            time.sleep(0.4)  # черга дописує журнал
            w, table, inside = measure(a, datetime.now(UTC), refused)
            windows.append(w)
            act = decide(windows, (d - last) * 24, failed)
            push(w, table, inside, act, GATE)
            print(f"{d:2} {day:%d.%m %a}  {name:22}{w.psi_max:6.2f}{w.auc:6.2f}{refused:8.0%}{w.mae:9.2f}{inside:9.0%}  {act}", flush=True)
            log.append({"day": d, "date": str(day), "event": name, "psi": w.psi_max, "auc": w.auc, "refused": refused,
                        "mae": w.mae, "inside": inside, "action": act, "at": a.isoformat()})
            if act == Action.RETRAIN:
                changed = changed or stamps[-2]  # перша погана доба: старіші поїздки описують інше місто
                version += 1
                ok, note = retrain(changed, f"v{version}")
                print(f"   перенавчання: {note}. {f'Випускаємо v{version}' if ok else 'Лишаємо стару'}", flush=True)
                last, failed = d, not ok
                if ok:
                    p.terminate()
                    p.wait(15)
                    p = serve()
            time.sleep(max(0, DAY - (time.perf_counter() - t0)))
    finally:
        p.terminate()
        Path("artifacts").mkdir(exist_ok=True)
        Path("artifacts/live.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
