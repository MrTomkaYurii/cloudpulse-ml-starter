"""Лекція 1: повний експеримент BikePulse, з якого взято всі числа в тексті.

15 000 поїздок, 1,8% дефектів трьох типів, три помилки ноутбука,
чотири моделі, 95% bootstrap-інтервали та P95 затримки одного запиту.

Запуск (гілка lec-01):  uv run python demos/lec01_full_benchmark.py
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split

from bikepulse.config import BikeDataConfig
from bikepulse.data import generate_bikepulse_trips

FEATURES = ["station_id", "is_hub", "distance_km", "hour", "is_weekend", "temp_c"]
TARGET = "duration_min"
DEFECT_SHARE = 0.018
LONG_TRIP_KM = 8.0


def inject_three_defects(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Псує 1,8% рядків: по третині на кожен тип дефекту."""
    df = df.copy()
    rng = np.random.default_rng(seed)
    bad = rng.choice(len(df), size=int(DEFECT_SHARE * len(df)), replace=False)
    unreturned, false_unlock, gps = np.array_split(bad, 3)
    df.loc[unreturned, TARGET] = 240.0  # велосипед не повернули
    df.loc[false_unlock, TARGET] = 0.2  # хибне розблокування
    df.loc[gps, "distance_km"] = -0.5  # збій GPS
    return df


def clean(df: pd.DataFrame, cfg: BikeDataConfig) -> pd.DataFrame:
    ok = df[TARGET].between(cfg.min_duration_min, cfg.max_duration_min) & (df["distance_km"] > 0)
    return df[ok].reset_index(drop=True)


def make_lgbm(seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(n_estimators=120, num_leaves=31, random_state=seed, verbose=-1)


def bootstrap_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def latencies_ms(model, row: pd.DataFrame, n: int = 300) -> np.ndarray:
    for _ in range(20):  # прогрів
        model.predict(row)
    out = np.empty(n)
    for i in range(n):
        t0 = time.perf_counter()
        model.predict(row)
        out[i] = (time.perf_counter() - t0) * 1000
    return out


def run(n_boot: int = 1000) -> dict:
    cfg = BikeDataConfig(n_trips=15_000)
    raw = inject_three_defects(
        generate_bikepulse_trips(cfg.n_trips, cfg.seed, inject_defects=False), cfg.seed
    )
    df = clean(raw, cfg)
    cut = int(0.8 * len(df))
    train, test = df.iloc[:cut], df.iloc[cut:]
    y = test[TARGET].to_numpy()
    res: dict = {"raw": len(raw), "clean": len(df), "train": len(train), "test": len(test)}

    # Помилка 1: ознака, відома лише після поїздки
    leak = [*FEATURES, "total_fee_uah"]
    res["leak"] = root_mean_squared_error(
        y, make_lgbm(cfg.seed).fit(train[leak], train[TARGET]).predict(test[leak])
    )
    # Помилка 2: випадковий поділ замість поділу за часом
    a, b, ya, yb = train_test_split(df[FEATURES], df[TARGET], test_size=0.2, random_state=cfg.seed)
    res["random"] = root_mean_squared_error(yb, make_lgbm(cfg.seed).fit(a, ya).predict(b))
    # Помилка 3: навчання на неочищених даних (перевірка на тих самих чистих)
    border = test["pickup_ts"].iloc[0]
    dirty = raw[raw["pickup_ts"] < border]
    res["dirty"] = root_mean_squared_error(
        y, make_lgbm(cfg.seed).fit(dirty[FEATURES], dirty[TARGET]).predict(test[FEATURES])
    )

    idx = bootstrap_indices(len(y), n_boot, cfg.seed)
    hub = test["is_hub"].to_numpy() == 1
    far = test["distance_km"].to_numpy() >= LONG_TRIP_KM
    res["n_hub"], res["n_far"] = int(hub.sum()), int(far.sum())
    res["n_far_train"] = int((train["distance_km"] >= LONG_TRIP_KM).sum())
    models = {
        "DummyMean": DummyRegressor(strategy="mean"),
        "Ridge": Ridge(alpha=10.0),
        "HistGB": HistGradientBoostingRegressor(random_state=cfg.seed),
        "LightGBM": make_lgbm(cfg.seed),
    }
    res["models"], res["boot"], res["lat"] = {}, {}, {}
    for name, model in models.items():
        pred = model.fit(train[FEATURES], train[TARGET]).predict(test[FEATURES])
        sq = (y - pred) ** 2
        boot = np.sqrt(sq[idx].mean(axis=1))
        lat = latencies_ms(model, test[FEATURES].iloc[:1])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        res["models"][name] = {
            "rmse": float(np.sqrt(sq.mean())), "lo": float(lo), "hi": float(hi),
            "mae": float(mean_absolute_error(y, pred)), "hub": float(np.sqrt(sq[hub].mean())),
            "far": float(np.sqrt(sq[far].mean())), "bias": float((y - pred).mean()),
            "mean_ms": float(lat.mean()), "p95": float(np.percentile(lat, 95)),
        }
        res["boot"][name], res["lat"][name] = boot, lat
    # Парне порівняння: різниця RMSE на тих самих bootstrap-вибірках
    for other in ("Ridge", "HistGB"):
        diff = res["boot"][other] - res["boot"]["LightGBM"]
        res[f"diff_{other}"] = [float(v) for v in np.percentile(diff, [2.5, 97.5])]
    return res


def main() -> None:
    r = run()
    print("=== BIKEPULSE: ТРИ ПОМИЛКИ НОУТБУКА ===")
    print(f"Сирі: {r['raw']} | чисті: {r['clean']} | відкинуто: {r['raw'] - r['clean']}")
    print(f"Навчання: {r['train']} | перевірка: {r['test']}")
    print(f"[1] Витік цілі (total_fee_uah)  RMSE = {r['leak']:.4f}")
    print(f"[2] Випадковий поділ            RMSE = {r['random']:.4f}")
    print(f"[3] Навчання на брудних даних   RMSE = {r['dirty']:.4f}")
    print("=== ЧЕСНА ПЕРЕВІРКА НА МАЙБУТНЬОМУ ===")
    print("Модель     RMSE    95% інтервал      MAE     Хаби     8+ км   P95, мс")
    for name, m in r["models"].items():
        print(
            f"{name:9s} {m['rmse']:.4f}  [{m['lo']:.4f}; {m['hi']:.4f}]  {m['mae']:.4f}"
            f"  {m['hub']:.4f}  {m['far']:7.4f}  {m['p95']:6.3f}"
        )
    for other in ("Ridge", "HistGB"):
        lo, hi = r[f"diff_{other}"]
        print(f"Різниця RMSE {other} - LightGBM: 95% CI [{lo:+.4f}; {hi:+.4f}]")


if __name__ == "__main__":
    main()
