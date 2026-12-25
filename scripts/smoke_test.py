"""Перевіряє живий сервіс одразу після випуску. Лише стандартна бібліотека (лекція 6).

python scripts/smoke_test.py http://127.0.0.1:7860 [очікуваний коміт]
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

TRIP = {"client_id": "smoke", "station_id": 9, "distance_km": 2.0, "temp_c": 18, "start_at": "2026-03-30T14:15:00+03:00"}


def call(url: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body else None
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, {"Content-Type": "application/json"}), timeout=5) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, {}
    except OSError:  # ще не слухає порт
        return 0, {}


def check(name: str, ok: bool, detail: object) -> None:
    print(f"{'ТАК' if ok else 'НІ '} {name}: {detail}", flush=True)
    if not ok:
        sys.exit(1)


def main(base: str, commit: str | None = None, wait: float = 40) -> None:
    start, status, info = time.monotonic(), 0, {}
    while status != 200 and time.monotonic() - start < wait:
        status, info = call(f"{base}/ready")
        time.sleep(0 if status == 200 else 0.5)
    check("сервіс готовий", status == 200, f"код {status} через {time.monotonic() - start:.1f} с")
    if commit:
        check("це саме той коміт", info.get("commit") == commit, str(info.get("commit"))[:12])
    status, eta = call(f"{base}/predict", TRIP)
    check("2 км це від 7 до 15 хвилин", status == 200 and 7 <= eta["eta_min"] <= 15, eta.get("eta_min", status))
    status, _ = call(f"{base}/predict", {**TRIP, "distance_km": float("nan")})
    check("NaN отримує відмову", status == 422, status)


if __name__ == "__main__":
    main(*sys.argv[1:3])
