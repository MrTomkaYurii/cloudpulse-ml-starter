"""Locust load testing script for CloudPulse FastAPI service (single + batch traffic)."""

from __future__ import annotations

import random

from locust import HttpUser, between, task


class CloudPulseUser(HttpUser):
    """Simulates realistic online ETA requests against /predict and /predict_batch."""

    wait_time = between(0.05, 0.25)

    @task(5)
    def predict_single(self) -> None:
        payload = {
            "pickup_zone": random.choice([132, 138, 161, 162, 236, 237]),
            "dropoff_zone": random.randint(1, 260),
            "trip_distance": round(random.uniform(0.5, 18.0), 2),
            "pickup_datetime": "2024-03-15T18:15:00",
            "passenger_count": random.choice([1.0, 2.0]),
            "client_id": f"user_{random.randint(1, 500)}",
        }
        self.client.post("/predict", json=payload)

    @task(1)
    def predict_batch(self) -> None:
        trips = [
            {
                "pickup_zone": random.randint(1, 260),
                "dropoff_zone": random.randint(1, 260),
                "trip_distance": round(random.uniform(0.5, 15.0), 2),
                "pickup_datetime": "2024-03-15T09:30:00",
                "passenger_count": 1.0,
            }
            for _ in range(16)
        ]
        self.client.post("/predict_batch", json={"trips": trips})
