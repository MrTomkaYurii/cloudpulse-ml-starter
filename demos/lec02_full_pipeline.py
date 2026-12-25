"""Лекція 2: повний експеримент BikePulse, з якого взято числа в тексті.

150 000 поїздок, контракт Pandera, карантин, ознаки на момент часу,
вплив параметра згладжування m і перевірка на витік.

Запуск (гілка lec-02):  uv run python demos/lec02_full_pipeline.py
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl

from bikepulse.contracts import (
    DataContractCircuitBreakerError,
    days_outside_mean,
    make_raw_trips,
    validate_with_quarantine,
)
from bikepulse.features import add_recent_eta, add_station_eta

BASE = ["station_id", "is_hub", "distance_km", "hour", "is_weekend", "temp_c"]
TARGET = "duration_min"
SEED = 42
M_GRID = (0.0, 1.0, 5.0, 10.0, 25.0, 50.0, 200.0)
K_GRID = (20, 50, 200, 500)


def rmse(sq: np.ndarray) -> float:
    return float(np.sqrt(sq.mean()))


def squared_errors(
    df: pl.DataFrame, cols: list[str], cut: int
) -> tuple[np.ndarray, float]:
    """Навчає LightGBM на минулому й повертає квадрати помилок на майбутньому."""
    x, y = df.select(cols).to_numpy(), df[TARGET].to_numpy()
    model = lgb.LGBMRegressor(
        n_estimators=120, num_leaves=31, random_state=SEED, verbose=-1
    )
    err = y[cut:] - model.fit(x[:cut], y[:cut]).predict(x[cut:])
    return err**2, float(err.mean())


def sparse_m_curve(clean: pl.DataFrame, n: int = 5_000) -> dict:
    """Рідкісні категорії: 40 станцій x 24 години. Прогноз = сама згладжена середня."""
    d = clean[:n].with_columns(
        (pl.col("station_id") * 100 + pl.col("hour")).alias("cat")
    )
    half = n // 2
    y = d[TARGET].to_numpy()
    prior = float(y[:half].mean())
    grid = (1, 2, 5, 10, 20, 50, 100, 300, 1000)
    as_station = d.drop("station_id").rename({"cat": "station_id"})
    curve = {}
    for m in grid:
        eta = add_station_eta(as_station, prior, float(m))["station_eta"].to_numpy()
        curve[m] = rmse((y - eta)[half:] ** 2)
    groups = d[half:].group_by("cat").len()
    # Оцінка m* = sigma^2 / tau^2 на всіх чистих даних
    full = clean.with_columns(
        (pl.col("station_id") * 100 + pl.col("hour")).alias("cat")
    )
    g = full.group_by("cat").agg(
        pl.col(TARGET).mean().alias("mu"), pl.col(TARGET).var().alias("v"), pl.len()
    )
    sizes, means = g["len"].to_numpy(), g["mu"].to_numpy()
    sigma2 = float(np.average(g["v"].to_numpy(), weights=sizes))
    tau2 = float(means.var(ddof=1)) - sigma2 / float(sizes.mean())
    return {
        "curve": curve,
        "cats": d["cat"].n_unique(),
        "per_cat": n / d["cat"].n_unique(),
        "seen": groups.height,
        "sigma2": sigma2,
        "tau2": tau2,
        "m_star": sigma2 / tau2,
        "prior_only": rmse((y[half:] - prior) ** 2),
    }


def story(raw: pl.DataFrame, clean: pl.DataFrame, cut: int) -> dict:
    """Один коміт коду, а файл trips_latest.parquet у сховищі тихо змінювали."""
    border = clean["pickup_ts"][cut]
    out: dict = {"monday": rmse(squared_errors(clean, BASE, cut)[0])}
    # Навчання на всіх рядках, разом із дефектними; перевірка на тих самих чистих
    dirty = pl.concat([raw.filter(pl.col("pickup_ts") < border), clean[cut:]])
    out["dirty"] = rmse(
        squared_errors(dirty, BASE, dirty.height - (clean.height - cut))[0]
    )
    # Застосунок оновили: з дня border відстань приходить у милях
    miles = clean.with_columns(
        pl.when(pl.col("pickup_ts") >= border)
        .then(pl.col("distance_km") * 0.621371)
        .otherwise(pl.col("distance_km"))
        .alias("distance_km")
    )
    sq, bias = squared_errors(miles, BASE, cut)
    out["miles"], out["miles_bias"] = rmse(sq), bias
    out["miles_dlq"] = validate_with_quarantine(miles)[2].dlq_rows
    days = days_outside_mean(miles, "distance_km", 2.6, 3.8)
    out["miles_days"], out["first_day"] = days.height, days["day"][0]
    out["clean_days"] = days_outside_mean(clean, "distance_km", 2.6, 3.8).height
    out["days"] = clean["pickup_ts"].dt.date().n_unique()
    return out


def run(n_boot: int = 500) -> dict:
    raw = make_raw_trips()
    clean, dlq, rep = validate_with_quarantine(raw)
    clean = clean.sort("pickup_ts")
    cut = int(0.8 * clean.height)
    prior = float(clean[:cut][TARGET].to_numpy().mean())
    res: dict = {
        "report": rep,
        "cut": cut,
        "test": clean.height - cut,
        "prior": prior,
        "from": clean["pickup_ts"][0],
        "border": clean["pickup_ts"][cut],
        "to": clean["pickup_ts"][-1],
        "dlq": dlq,
    }
    # Аварія: 9 000 рядків зі станцією 0
    broken = raw.with_columns(
        pl.when(pl.int_range(pl.len()) < 9_000)
        .then(0)
        .otherwise(pl.col("station_id"))
        .alias("station_id")
    )
    try:
        validate_with_quarantine(broken)
    except DataContractCircuitBreakerError as err:
        res["breaker"] = str(err)

    sets: dict[str, tuple[pl.DataFrame, list[str]]] = {"без історії": (clean, BASE)}
    for m in M_GRID:  # m = 0 замінюємо крихітним числом, щоб не ділити на нуль
        sets[f"eta m={m:g}"] = (
            add_station_eta(clean, prior, m or 1e-9),
            [*BASE, "station_eta"],
        )
    for k in K_GRID:
        sets[f"останні {k}"] = (
            add_recent_eta(clean, prior, k),
            [*BASE, "recent_eta"],
        )
    for k in (3, 20):
        y = pl.col(TARGET)
        for leak in (True, False):
            past = y if leak else y.shift(1)
            col = (
                past.rolling_mean(k, min_samples=1).over("station_id").alias("roll")
            )
            sets[f"вікно {k}, {'ВИТІК' if leak else 'shift(1)'}"] = (
                clean.with_columns(col),
                [*BASE, "roll"],
            )

    idx = np.random.default_rng(SEED).integers(
        0, res["test"], size=(n_boot, res["test"])
    )
    res["rows"], boot0 = {}, None
    for name, (df, cols) in sets.items():
        sq, bias = squared_errors(df, cols, cut)
        boot = np.sqrt(sq[idx].mean(axis=1))
        boot0 = boot if boot0 is None else boot0
        lo, hi = np.percentile(boot0 - boot, [2.5, 97.5])
        res["rows"][name] = {
            "rmse": rmse(sq),
            "bias": bias,
            "lo": float(lo),
            "hi": float(hi),
        }

    end = pl.col("pickup_ts") + pl.duration(seconds=pl.col(TARGET) * 60)
    unfinished = clean.select(
        (end.shift(1).over("station_id") > pl.col("pickup_ts")).alias("u")
    )["u"]
    res["unfinished"] = (
        int(unfinished.sum()),
        float(unfinished.fill_null(False).to_numpy().mean()),
    )

    t = clean["pickup_ts"][cut]
    changed = clean.with_columns(
        pl.when(pl.col("pickup_ts") >= t)
        .then(999.0)
        .otherwise(pl.col(TARGET))
        .alias(TARGET)
    )
    res["leak_test"] = {}
    for name, leaky in (("shift(1)", False), ("без shift(1)", True)):
        a, b = (
            add_station_eta(d, prior, leaky=leaky)[: cut + 1]["station_eta"]
            for d in (clean, changed)
        )
        res["leak_test"][name] = float((a - b).abs().to_numpy().max())
    res["story"] = story(raw, clean, cut)
    res["sparse"] = sparse_m_curve(clean)
    return res


def main() -> None:
    r = run()
    rep = r["report"]
    h = r["story"]
    print("=== 0. ОДИН КОД, РІЗНІ ДАНІ ===")
    print(
        f"Чистий файл {h['monday']:.4f} | з дефектами "
        f"{h['dirty']:.4f} | відстань у милях {h['miles']:.4f}"
    )
    print(
        f"Милі: перевірка меж відкинула {h['miles_dlq']} "
        "рядків, перевірка середнього за день "
        f"спрацювала в {h['miles_days']} днях (перший {h['first_day']:%d.%m.%Y}), "
        f"на чистих даних у {h['clean_days']} з {h['days']}"
    )
    print("=== 1. КОНТРАКТ І КАРАНТИН ===")
    print(
        f"Усього {rep.total_rows} | чисті {rep.clean_rows} "
        f"| карантин {rep.dlq_rows} ({rep.bad_ratio:.2%})"
    )
    for why, n in rep.reasons.items():
        print(f"  {n:5d}  {why}")
    print(f"Аварія: {r['breaker']}")
    print("=== 2. ПОХИБКА НА МАЙБУТНЬОМУ, хв ===")
    print(
        f"Навчання {r['cut']}, перевірка {r['test']} (з "
        f"{r['border']:%d.%m.%Y}), mu0 = {r['prior']:.3f}"
    )
    print("Ознаки                RMSE    зсув    виграш, 95% інтервал")
    for name, v in r["rows"].items():
        print(
            f"{name:20s} {v['rmse']:.4f}  {v['bias']:+.3f} "
            f" [{v['lo']:+.4f}; {v['hi']:+.4f}]"
        )
    print("=== 3. ВИТІК ===")
    for name, d in r["leak_test"].items():
        print(
            f"{name:13s} найбільша зміна минулого = "
            f"{d:.4f}  {'PASS' if d == 0 else 'FAIL'}"
        )
    print(
        f"Попередня поїздка станції ще триває: "
        f"{r['unfinished'][0]} разів ({r['unfinished'][1]:.1%})"
    )
    s = r["sparse"]
    print("=== 4. РІДКІСНІ КАТЕГОРІЇ: станція x година, 5 000 поїздок ===")
    print(
        f"Категорій {s['cats']}, у середньому {s['per_cat']:.1f} поїздки на кожну"
    )
    print("  ".join(f"m={m}: {v:.3f}" for m, v in s["curve"].items()))
    print(
        f"Лише mu0: {s['prior_only']:.3f} | sigma2={s['sigma2']:.1f}, "
        f"tau2={s['tau2']:.2f}, m*={s['m_star']:.0f}"
    )


if __name__ == "__main__":
    main()
