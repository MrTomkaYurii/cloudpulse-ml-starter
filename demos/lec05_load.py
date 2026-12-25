"""Лекція 5: запускає сервіс у різних варіантах і навантажує його Locust. Таблиця йде у файл."""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from sqlalchemy import create_engine, text

PG = os.environ["DATABASE_URL"]
LITE = "sqlite:////tmp/journal.db"
VARIANTS = {
    "naive": ("lec05_naive_service:app", {"NAIVE": "1"}),
    "sqlite_background": ("bikepulse.serving.app:app", {"LOG_URL": LITE, "LOG_MODE": "background"}),
    "postgres_background": ("bikepulse.serving.app:app", {"LOG_URL": PG, "LOG_MODE": "background"}),
    "postgres_queue": ("bikepulse.serving.app:app", {"LOG_URL": PG, "LOG_MODE": "queue"}),
}


def journal_rows(url: str) -> int:
    try:
        with create_engine(url).connect() as conn:
            return conn.execute(text("SELECT count(*) FROM prediction_log")).scalar_one()
    except Exception:
        return 0


def run(name: str, users: int, seconds: int, port: int) -> dict:
    target, extra = VARIANTS[name]
    env = {**os.environ, **extra, "PYTHONPATH": "src:demos"}
    Path("/tmp/journal.db").unlink(missing_ok=True)
    before = journal_rows(env.get("LOG_URL", PG))
    server = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "uvicorn", target, "--port", str(port), "--log-level", "critical",
                               "--no-access-log"], env=env, stderr=subprocess.DEVNULL)
    res: dict = {}
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        out = f"/tmp/load_{name}_{users}"
        subprocess.run([sys.executable, "-m", "locust", "-f", "load_tests/locustfile.py", "--headless", "-u", str(users), "-r", str(users),
                        "-t", f"{seconds}s", "--host", f"http://127.0.0.1:{port}", "--csv", out, "--only-summary", "--loglevel", "ERROR"],
                       env=env, capture_output=True, check=False)
        row = next(csv.DictReader(open(out + "_stats.csv", encoding="utf-8")))
        n, rps, mean = int(row["Request Count"]), float(row["Requests/s"]), float(row["Average Response Time"])
        res = {"variant": name, "users": users, "requests": n, "failures": int(row["Failure Count"]), "rps": round(rps, 1),
               "mean_ms": round(mean, 1), "little_L": round(rps * mean / 1000, 1), "p50": row["50%"], "p95": row["95%"], "p99": row["99%"]}
    finally:
        server.terminate()  # сервіс дописує журнал і лише тоді виходить
        try:
            server.wait(15)
        except subprocess.TimeoutExpired:
            server.kill()
    res["logged"] = journal_rows(env.get("LOG_URL", PG)) - before
    print(" ".join(f"{k}={v}" for k, v in res.items()), flush=True)
    return res


if __name__ == "__main__":
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(VARIANTS)
    seconds = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    rows = [run(n, u, seconds, 8100 + i) for i, (n, u) in enumerate((n, u) for n in names for u in (10, 50, 100))]
    with open(f"artifacts/load_{names[0]}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
