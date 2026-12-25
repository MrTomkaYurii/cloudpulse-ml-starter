"""Раз на добу порівнює запити й похибку з навчальними даними і віддає числа в Pushgateway.

python scripts/monitor.py 2026-04-06T00:00 2026-04-07T00:00
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
from sqlalchemy import create_engine, text

from bikepulse.monitoring.drift import compare, domain_auc
from bikepulse.monitoring.trigger import Window
from bikepulse.training import clean, load_trips, split

FEATURES = ["station_id", "distance_km", "hour", "is_weekend", "temp_c"]
MODELS = Path(os.getenv("MODEL_DIR", "models"))
SQL = """SELECT p.station_id, p.distance_km, p.hour, p.is_weekend, p.temp_c, p.eta_min, r.actual_min
         FROM prediction_log p LEFT JOIN ride_result r USING (request_id) WHERE p.ts >= :a AND p.ts < :b"""


def measure(a: datetime, b: datetime, refused: float = 0.0) -> tuple[Window, pd.DataFrame, float | None]:
    info = json.loads((MODELS / "champion.json").read_text(encoding="utf-8"))
    run = date.fromisoformat(info.get("reference_date", info["run_date"]))
    ref = split(clean(load_trips(run)), run)[0]
    with create_engine(os.environ["DATABASE_URL"]).connect() as conn:
        cur = pd.read_sql(text(SQL), conn, params={"a": a, "b": b})
    if len(cur) < 100:
        raise SystemExit(f"Лише {len(cur)} прогнозів: порівнювати нічого")
    ref = ref[ref["is_weekend"].isin(cur["is_weekend"].unique())]  # робочу добу порівнюємо з робочими
    table = compare(ref[FEATURES], cur[FEATURES])
    done = cur.dropna(subset=["actual_min"])
    err = (done["actual_min"] - done["eta_min"]).abs()
    inside = float((err <= info["half_width_90"]).mean()) if len(done) else None
    mae = float(err.mean()) if len(done) else None
    return Window(float(table["psi"].max()), domain_auc(ref[FEATURES], cur[FEATURES]), refused, mae), table, inside


def push(w: Window, table: pd.DataFrame, inside: float | None, action: str, gateway: str) -> None:
    reg = CollectorRegistry()
    g = Gauge("bikepulse_psi", "Індекс стабільності", ["feature"], registry=reg)
    for name, value in table["psi"].items():
        g.labels(name).set(value)
    Gauge("bikepulse_domain_auc", "Чи відрізняються запити від навчальних", registry=reg).set(w.auc)
    if w.mae is not None and inside is not None:
        Gauge("bikepulse_mae_minutes", "Середня похибка доби", registry=reg).set(w.mae)
        Gauge("bikepulse_coverage_ratio", "Частка поїздок у межах 90 %", registry=reg).set(inside)
    Gauge("bikepulse_action", "Рішення автомата", ["action"], registry=reg).labels(action).set(1)
    push_to_gateway(gateway, job="bikepulse_monitor", registry=reg)


if __name__ == "__main__":
    w, table, inside = measure(*(datetime.fromisoformat(x) for x in sys.argv[1:3]))
    print(table.round(3).to_string(), "\n", w, "\nу межах", inside)
