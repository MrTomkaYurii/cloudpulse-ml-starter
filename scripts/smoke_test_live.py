"""Post-deployment live HTTPS smoke test with Wake-Up Retry for Hugging Face Spaces (v0.7)."""

from __future__ import annotations

import argparse
import time

import httpx


def run_live_smoke_test(base_url: str, timeout_seconds: float = 60.0) -> None:
    """Wake up Space, verify /ready, /model-info, /predict SLA and Conformal interval validity."""
    url = base_url.rstrip("/")
    deadline = time.monotonic() + timeout_seconds
    delay = 1.5
    ready_ok = False

    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{url}/ready", timeout=5.0)
            if r.status_code == 200 and r.json().get("ready"):
                ready_ok = True
                break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(delay)
        delay = min(delay * 1.6, 8.0)

    if not ready_ok:
        raise RuntimeError(f"Smoke test FAILED: {url}/ready did not respond 200 within {timeout_seconds}s")

    info = httpx.get(f"{url}/model-info", timeout=5.0)
    info.raise_for_status()

    payload = {
        "pickup_zone": 132,
        "dropoff_zone": 161,
        "trip_distance": 12.0,
        "pickup_datetime": "2024-03-15T18:00:00",
        "passenger_count": 1.0,
        "client_id": "ci_smoke_test",
    }
    pred = httpx.post(f"{url}/predict", json=payload, timeout=10.0)
    pred.raise_for_status()
    body = pred.json()
    assert body["interval_low"] < body["eta_minutes"] < body["interval_high"]
    print(f"[PASS] Live smoke test succeeded on {url} | eta={body['eta_minutes']} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    args = parser.parse_args()
    run_live_smoke_test(args.url)
