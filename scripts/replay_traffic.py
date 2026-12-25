"""Live traffic replay with Wake-Up Retry (a free Render service sleeps after 15 idle minutes)."""

from __future__ import annotations

import argparse
import random
import time

import httpx


def wait_for_ready(base_url: str, timeout_seconds: float = 180.0) -> None:
    """Poll /ready with exponential backoff until the cloud service wakes up."""
    deadline = time.monotonic() + timeout_seconds
    delay = 1.0
    url = f"{base_url.rstrip('/')}/ready"
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(url, timeout=5.0)
            if resp.status_code == 200 and resp.json().get("ready"):
                print(f"[OK] Service ready: {resp.json()}")
                return
        except Exception:  # noqa: BLE001
            pass
        print(f"[WAIT] Waking up {base_url} (retry in {delay:.1f}s)...")
        time.sleep(delay)
        delay = min(delay * 1.8, 10.0)
    raise TimeoutError(f"Cloud service {base_url} did not become ready within {timeout_seconds}s")


def replay_traffic(base_url: str, n_requests: int = 100) -> None:
    """Send realistic ETA requests and print live /ab-report summary."""
    wait_for_ready(base_url)
    ok = 0
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=10.0) as client:
        for i in range(n_requests):
            payload = {
                "pickup_zone": random.choice([132, 138, 161, 162, 236, 237]),
                "dropoff_zone": random.randint(1, 260),
                "trip_distance": round(random.uniform(0.5, 18.0), 2),
                "pickup_datetime": "2024-03-15T18:15:00",
                "passenger_count": 1.0,
                "client_id": f"client_{i}",
            }
            r = client.post("/predict", json=payload)
            if r.status_code == 200:
                ok += 1
        ab = client.get("/ab-report").json()
    print(f"Replayed {ok}/{n_requests} requests | /ab-report = {ab}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()
    replay_traffic(args.url, args.n)
