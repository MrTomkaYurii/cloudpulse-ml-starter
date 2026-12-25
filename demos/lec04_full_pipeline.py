"""Лекція 4: щотижневе перенавчання. Prefect веде кроки, ворота вирішують, реєстр перемикає аліаси."""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import warnings
from datetime import date, timedelta
from pathlib import Path

os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact
from prefect.cache_policies import INPUTS, TASK_SOURCE
from prefect.context import get_run_context
from prefect.tasks import exponential_backoff
from sqlalchemy.exc import OperationalError

from bikepulse.gates import Decision, decide
from bikepulse.online_store import get_engine, upsert
from bikepulse.registry import TRUSTED, load_model, save_model
from bikepulse.training import ALL, BASE, CANDIDATES, abs_errors, clean, fit, load_trips, request_p95_ms, split, station_features

warnings.filterwarnings("ignore")
logging.getLogger("mlflow").setLevel(logging.ERROR)
MODEL = "bikepulse_weekly"
FIRST_WEEK = pd.Timestamp("2026-03-08")
CACHE = {"cache_policy": INPUTS + TASK_SOURCE, "persist_result": True, "cache_expiration": timedelta(days=7)}


def is_temporary(task, task_run, state) -> bool:
    """Повторюємо лише збої зв'язку. Помилка в даних від повтору не зникне."""
    try:
        state.result()
    except (OperationalError, ConnectionError, TimeoutError):
        return True
    except Exception:
        return False
    return False


@task(name="prepare_data", retries=2, retry_delay_seconds=5, retry_condition_fn=is_temporary, **CACHE)
def prepare_data(run_date: date) -> dict:
    """Пише очищені поїздки у файл і передає далі лише шлях і хеш."""
    df = clean(load_trips(run_date))
    path = Path("artifacts") / f"run_date={run_date}" / "trips.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return {"path": str(path), "rows": len(df), "sha": hashlib.sha256(path.read_bytes()).hexdigest()[:12]}


@task(name="train", task_run_name="train_{name}", **CACHE)
def train(name: str, data: dict, run_date: date) -> str:
    features, params = CANDIDATES[name]
    fresh, _ = split(pd.read_parquet(data["path"]), run_date)
    path = Path(data["path"]).with_name(f"{name}.skops")
    save_model(fit(fresh, features, params), path)
    return str(path)


def register(model, sample: pd.DataFrame, tags: dict[str, str]) -> str:
    with mlflow.start_run(run_name=tags["candidate"]):
        info = mlflow.sklearn.log_model(
            model, name="model", serialization_format="skops", skops_trusted_types=TRUSTED,
            input_example=sample[list(model.feature_name_)].head(2), registered_model_name=MODEL, tags=tags,
        )
    for k, v in tags.items():
        MlflowClient().set_model_version_tag(MODEL, info.registered_model_version, k, v)
    return str(info.registered_model_version)


@task(name="ensure_champion")
def ensure_champion(data: dict) -> str:
    """У першому запуску чинної моделі ще немає: навчаємо її на першому тижні березня."""
    client = MlflowClient()
    if not client.search_registered_models(f"name='{MODEL}'"):
        df = pd.read_parquet(data["path"])
        v = register(fit(df[df["pickup_ts"] < FIRST_WEEK], ALL, BASE), df, {"candidate": "first_week"})
        client.set_registered_model_alias(MODEL, "champion", v)
    return str(client.get_model_version_by_alias(MODEL, "champion").version)


@task(name="gates", task_run_name="gates_{name}")
def gates(name: str, model_path: str, champion: str, data: dict, run_date: date) -> Decision:
    _, exam = split(pd.read_parquet(data["path"]), run_date)
    old, new = mlflow.sklearn.load_model(f"models:/{MODEL}/{champion}"), load_model(Path(model_path))
    r = decide(
        abs_errors(old, exam), abs_errors(new, exam),
        {"хаби": (exam["is_hub"] == 1).to_numpy(), "довгі": (exam["distance_km"] >= 6).to_numpy()},
        request_p95_ms(new, exam), Path(model_path).stat().st_size / 1e6,
    )
    verdict = "ПРОЙШЛА" if r.approved else "ЗУПИНЕНО: " + ", ".join(r.failed)
    get_run_logger().info(f"{name}: виграш {r.gain:+.3f} хв, p={r.p_value:.4f}, хаби {r.slice_loss['хаби']:+.2f} хв, P95 {r.p95_ms:.1f} мс. {verdict}")
    return r


@task(name="promote", retries=2, retry_delay_seconds=5, retry_condition_fn=is_temporary)
def promote(name: str, model_path: str, champion: str, data: dict) -> str:
    """Спершу запам'ятовуємо стару версію, потім переставляємо champion."""
    client = MlflowClient()
    v = register(load_model(Path(model_path)), pd.read_parquet(data["path"]), {"candidate": name, "data_sha": data["sha"]})
    client.set_registered_model_alias(MODEL, "rollback", champion)
    client.set_registered_model_alias(MODEL, "champion", v)
    return v


@task(name="write_features", retries=3, retry_delay_seconds=exponential_backoff(backoff_factor=2), retry_jitter_factor=0.5, retry_condition_fn=is_temporary)
def write_features(data: dict, run_date: date, outage: int = 0) -> int:
    """outage: скільки перших спроб штучно зірвати, щоб побачити повтори."""
    if get_run_context().task_run.run_count <= outage:
        raise ConnectionError("навчальний збій: база не відповідає")
    return upsert(get_engine(), station_features(pd.read_parquet(data["path"]), run_date), run_date)


def report(run_date: date, results: dict[str, Decision], champion: str) -> str:
    head = "| Кандидат | Виграш, хв | 95% інтервал | p | Хаби, хв | P95, мс | Рішення |\n|---|---:|---|---:|---:|---:|---|\n"
    rows = [f"| {n} | {r.gain:+.3f} | {r.ci[0]:+.3f} … {r.ci[1]:+.3f} | {r.p_value:.4f} | {r.slice_loss['хаби']:+.2f} | {r.p95_ms:.1f} | {'пройшла' if r.approved else 'зупинено: ' + ', '.join(r.failed)} |" for n, r in results.items()]
    return f"# Перенавчання {run_date}\n\n" + head + "\n".join(rows) + f"\n\nЧинна модель: версія {champion}\n"


@flow(name="bikepulse-weekly", flow_run_name="week_{run_date}", timeout_seconds=1800, log_prints=True)
def weekly(run_date: date, outage: int = 0) -> dict:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("bikepulse_lec04")
    data = prepare_data(run_date)
    champion = ensure_champion(data)
    futures = {n: train.submit(n, data, run_date) for n in CANDIDATES}  # три навчання паралельно
    paths = {n: f.result() for n, f in futures.items()}  # чекаємо всіх, щоб навчання не заважало заміру часу
    results = {n: gates(n, p, champion, data, run_date) for n, p in paths.items()}
    passed = [n for n, r in results.items() if r.approved]
    if passed:
        best = max(passed, key=lambda n: results[n].gain)
        old, champion = champion, promote(best, paths[best], champion, data)
        print(f"@champion: версія {old} -> {champion} ({best}); @rollback: версія {old}")
    else:
        print(f"Жодна модель не пройшла. @champion лишається на версії {champion}")
    create_markdown_artifact(
        key="gate-report", markdown=report(run_date, results, champion), description=f"Рішення воріт за {run_date}"
    )
    rows = write_features(data, run_date, outage)
    print(f"Ознаки станцій у базі: {rows} рядків")
    return {"champion": champion, "passed": passed, "rows": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_date", type=date.fromisoformat)
    ap.add_argument("--outage", type=int, default=0)
    a = ap.parse_args()
    weekly(a.run_date, a.outage)
