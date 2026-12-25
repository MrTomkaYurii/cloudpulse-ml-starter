"""Лекція 5: сервіс із п'ятьма помилками. Так робити не треба."""
import os

import pandas as pd
import skops.io as sio
from fastapi import FastAPI
from sqlalchemy import create_engine, text

from bikepulse.registry import TRUSTED

app = FastAPI()


@app.get("/health")
async def health() -> dict:
    return {"status": "alive"}


@app.post("/predict")
async def predict(trip: dict) -> dict:  # 1) async, хоча далі все блокує; 2) вхід не перевірено
    model = sio.load("models/champion.skops", trusted=TRUSTED)  # 3) модель читаємо на кожен запит
    engine = create_engine(os.environ["DATABASE_URL"])  # 4) нове з'єднання на кожен запит
    with engine.connect() as conn:  # 5) база мовчить, і користувач мовчки чекає
        is_hub = conn.execute(text("SELECT is_hub FROM station_online_features WHERE station_id = :s"),
                              {"s": trip["station_id"]}).scalar_one()
    x = pd.DataFrame([{**trip, "is_hub": float(is_hub)}])[list(model.feature_name_)]
    return {"eta_min": float(model.predict(x)[0])}
