"""Лекція 6: чотирнадцять поганих запитів і код відповіді. Чистий код, без тестів, щоб побачити все разом.

PYTHONPATH=src python demos/lec07_probe.py            новий сервіс
PYTHONPATH=../old/src python demos/lec07_probe.py     сервіс із гілки lec-06
"""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

from sqlalchemy import create_engine, text

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "security"))
from test_fuzz import ATTACKS, TRIP  # noqa: E402


def main() -> None:
    url = f"sqlite:///{tempfile.mkdtemp()}/s.db"
    with create_engine(url).begin() as c:
        c.execute(text("CREATE TABLE station_online_features (station_id INTEGER, is_hub BOOLEAN)"))
        c.execute(text("INSERT INTO station_online_features VALUES (9, 0)"))
    os.environ.update(DATABASE_URL=url, LOG_URL=url, ROUTING_MODE="single")
    logging.disable(logging.CRITICAL)
    from fastapi.testclient import TestClient

    from bikepulse.serving.app import app

    codes = {}
    with TestClient(app, raise_server_exceptions=False) as api:
        for name, change in ATTACKS.items():
            r = api.post("/predict", content=json.dumps({**TRIP, **change}).encode(), headers={"Content-Type": "application/json"})
            codes[name] = r.status_code
    names = list(codes)
    for a, b in zip(names[::2], names[1::2], strict=True):
        print(f"{codes[a]}  {a:26}{codes[b]}  {b}")
    print("разом:", ", ".join(f"{k} × {n}" for k, n in sorted(Counter(codes.values()).items())))


if __name__ == "__main__":
    main()
