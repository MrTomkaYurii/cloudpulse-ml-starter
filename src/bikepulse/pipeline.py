"""Три стадії конвеєра даних. Їх запускає DVC за файлом dvc.yaml."""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import yaml

from bikepulse.contracts import make_raw_trips, validate_with_quarantine
from bikepulse.features import add_recent_eta, add_station_eta, online_snapshot

DATA = Path("data")


def save(df: pl.DataFrame, name: str) -> None:
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    print(f"{path.as_posix()}: {df.height} рядків")


def prepare(p: dict) -> None:
    save(
        make_raw_trips(p["data"]["n_rows"], p["data"]["seed"]), "raw/trips.parquet"
    )


def validate(p: dict) -> None:
    raw = pl.read_parquet(DATA / "raw/trips.parquet")
    clean, dlq, rep = validate_with_quarantine(raw, p["contracts"]["max_bad_ratio"])
    save(clean, "clean/trips.parquet")
    save(dlq, "quarantine/dlq.parquet")
    print(f"bad_ratio = {rep.bad_ratio:.2%}, запобіжник: OK")


def features(p: dict) -> None:
    f = p["features"]
    clean = pl.read_parquet(DATA / "clean/trips.parquet").sort("pickup_ts")
    prior = float(
        clean[: int(0.8 * clean.height)]["duration_min"].to_numpy().mean()
    )
    out = add_station_eta(clean, prior, f["m"])
    out = add_recent_eta(out, prior, f["k"], f["m"], f["delay_min"])
    save(out, "features/train_pit.parquet")
    save(online_snapshot(clean, prior, f["m"]), "features/station_online.parquet")


STAGES = {"prepare": prepare, "validate": validate, "features": features}

if __name__ == "__main__":
    STAGES[sys.argv[1]](
        yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    )
