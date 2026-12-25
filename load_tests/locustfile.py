"""Навантаження BikePulse: кожен віртуальний клієнт чекає відповіді й одразу питає знову."""
import os
import random

from locust import FastHttpUser, constant, task

NAIVE = os.getenv("NAIVE") == "1"


class Rider(FastHttpUser):
    wait_time = constant(0)

    @task
    def eta(self) -> None:
        body = {"station_id": random.randint(1, 40), "distance_km": round(random.lognormvariate(1, 0.55) + 0.3, 2),
                "temp_c": round(random.uniform(2, 20), 1)}
        body |= {"hour": random.randint(6, 22), "is_weekend": 0} if NAIVE else {
            "client_id": f"rider_{random.randint(0, 2999)}", "start_at": f"2026-03-30T{random.randint(6, 22):02}:15:00+03:00"}
        with self.client.post("/predict", json=body, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
