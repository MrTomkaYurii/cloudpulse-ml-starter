"""Дані, кандидати й заміри для щотижневого перенавчання (лекції 4 і 6)."""
from __future__ import annotations

import time
from datetime import date, timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd

from bikepulse.data import generate_bikepulse_trips

ALL = ["station_id", "is_hub", "distance_km", "hour", "is_weekend", "temp_c"]
NO_STATION = ["distance_km", "hour", "is_weekend", "temp_c"]
TARGET = "duration_min"
BASE = {"n_estimators": 437, "num_leaves": 7, "learning_rate": 0.0318}
# лекція 6: довша поїздка не може бути швидшою. Одиниця стоїть на місці distance_km
MONOTONE = {**BASE, "monotone_constraints": [0, 0, 1, 0, 0, 0]}
CANDIDATES: dict[str, tuple[list[str], dict]] = {
    "same_recipe": (ALL, BASE),
    "no_station": (NO_STATION, BASE),
    "big_forest": (ALL, {"n_estimators": 1500, "num_leaves": 63, "learning_rate": 0.01}),
}


def load_trips(run_date: date) -> pd.DataFrame:
    """Поїздки березня, які вже відбулися на run_date. Поточний час у коді не згадуємо."""
    df = generate_bikepulse_trips(n_rows=14_400, seed=42, inject_defects=True)
    return df[df["pickup_ts"] < pd.Timestamp(run_date)].reset_index(drop=True)


def clean(df: pd.DataFrame, max_bad: float = 0.05) -> pd.DataFrame:
    """Відкидає неможливі рядки й зупиняє конвеєр, якщо їх забагато."""
    ok = df["duration_min"].between(1, 90) & df["distance_km"].between(0.1, 30)
    if (~ok).mean() > max_bad:
        raise ValueError(f"Бракованих рядків {(~ok).mean():.1%}, дозволено {max_bad:.0%}")
    return df[ok].reset_index(drop=True)


def split(df: pd.DataFrame, run_date: date, test_days: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Останні дні лишаємо для екзамену, усе раніше йде на навчання."""
    cut = pd.Timestamp(run_date - timedelta(days=test_days))
    return df[df["pickup_ts"] < cut], df[df["pickup_ts"] >= cut]


def fit(df: pd.DataFrame, features: list[str], params: dict, seed: int = 42) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**params, random_state=seed, n_jobs=1, verbose=-1).fit(df[features], df[TARGET])


def distance_limit(train: pd.DataFrame, enough: int = 30) -> float:
    """Найбільша відстань, далі за яку ще є хоча б enough навчальних поїздок."""
    return float(np.floor(train["distance_km"].nlargest(enough).iloc[-1]))


def abs_errors(model: lgb.LGBMRegressor, df: pd.DataFrame) -> np.ndarray:
    return np.abs(df[TARGET] - model.predict(df[list(model.feature_name_)])).to_numpy()


def request_p95_ms(model: lgb.LGBMRegressor, df: pd.DataFrame, runs: int = 200, routes: int = 40) -> float:
    """P95 запиту на 40 маршрутів: прогрів, три серії, медіана."""
    x, ms = df[list(model.feature_name_)].to_numpy(), []
    for i in range(30 + 3 * runs):
        t = time.perf_counter()
        model.predict(x[i % runs : i % runs + routes])
        ms.append((time.perf_counter() - t) * 1000)
    return float(np.median([np.percentile(s, 95) for s in np.split(np.array(ms[30:]), 3)]))


def station_features(df: pd.DataFrame, run_date: date) -> list[dict]:
    """Ознаки 40 станцій за останні сім днів перед run_date."""
    end = pd.Timestamp(run_date)
    week, day = df[df["pickup_ts"] >= end - pd.Timedelta(days=7)], df[df["pickup_ts"] >= end - pd.Timedelta(days=1)]
    per_day = week.groupby("station_id").size() / 7
    out = week.groupby("station_id").agg(is_hub=("is_hub", "max"), avg_duration_7d=(TARGET, "mean")).reset_index()
    out["demand_ratio_24h"] = (out["station_id"].map(day.groupby("station_id").size()).fillna(0) / out["station_id"].map(per_day)).round(3)
    out["avg_duration_7d"] = out["avg_duration_7d"].round(3)
    out["is_hub"] = out["is_hub"].astype(bool)
    return out.to_dict("records")
