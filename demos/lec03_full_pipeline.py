"""Лекція 3: облік дослідів, пошук за двома критеріями, межі прогнозу, безпечний файл, реєстр."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
import warnings
from pathlib import Path

os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import root_mean_squared_error as rmse

from bikepulse.conformal import adaptive_half_widths, conformal_quantile, coverage, group_quantiles
from bikepulse.data import generate_bikepulse_trips
from bikepulse.registry import TRUSTED, load_model, save_model, unknown_types

warnings.filterwarnings("ignore")
for name in ("mlflow", "mlflow.tracking._model_registry.fluent", "mlflow.store.model_registry.abstract_store"):
    logging.getLogger(name).setLevel(logging.ERROR)
optuna.logging.set_verbosity(optuna.logging.WARNING)

FEATURES = ["station_id", "is_hub", "distance_km", "hour", "is_weekend", "temp_c"]
TARGET = "duration_min"
MODEL = "bikepulse_eta"
SLA_MS = float(os.getenv("SLA_MS", "2.5"))
N_TRIALS = 18
ROUTES = 40  # один запит: час до кожної з 40 станцій
LONG_KM = 6.0


def request_p95_ms(model: lgb.LGBMRegressor, x: np.ndarray, runs: int = 200) -> float:
    """P95 часу запиту. Перші 30 викликів не рахуємо, далі беремо медіану трьох замірів."""
    ms = []
    for i in range(30 + 3 * runs):
        batch = x[i % runs : i % runs + ROUTES]
        t = time.perf_counter()
        model.predict(batch)
        ms.append((time.perf_counter() - t) * 1000)
    return float(np.median([np.percentile(part, 95) for part in np.split(np.array(ms[30:]), 3)]))


def git_sha() -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return r.stdout.strip() or "без git"


def register(model: lgb.LGBMRegressor, x: pd.DataFrame, alias: str, tags: dict[str, str]) -> int:
    """Нова версія в реєстрі: файл skops, підпис входу й виходу, теги, аліас."""
    info = mlflow.sklearn.log_model(
        model, name="model", serialization_format="skops", skops_trusted_types=TRUSTED,
        signature=infer_signature(x, model.predict(x)), input_example=x.head(2), registered_model_name=MODEL,
    )
    client, v = MlflowClient(), info.registered_model_version
    for key, value in tags.items():
        client.set_model_version_tag(MODEL, v, key, value)
    client.set_registered_model_alias(MODEL, alias, v)
    return v


def main() -> dict:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("bikepulse_lec03")
    df = generate_bikepulse_trips(n_rows=6000, seed=42, inject_defects=False)
    tr, va, ca, te = df[:3000], df[3000:3600], df[3600:4800], df[4800:]
    data_hash = f"{pd.util.hash_pandas_object(df).sum():x}"[:12]
    probe = va[FEATURES].to_numpy()

    def fit(params: dict) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(**params, random_state=42, n_jobs=1, verbose=-1).fit(tr[FEATURES], tr[TARGET])

    if not MlflowClient().search_registered_models(f"name='{MODEL}'"):
        with mlflow.start_run(run_name="baseline"):
            base = {"n_estimators": 100, "num_leaves": 31, "learning_rate": 0.1}
            m0 = fit(base)
            s0 = (float(rmse(va[TARGET], m0.predict(va[FEATURES]))), request_p95_ms(m0, probe))
            mlflow.log_params(base)
            mlflow.log_metrics({"val_rmse": s0[0], "p95_ms": s0[1]})
            v0 = register(m0, tr[FEATURES], "champion", {"data_hash": data_hash})
        print(f"=== 0. Базова модель: RMSE {s0[0]:.3f} хв, P95 {s0[1]:.3f} мс, версія {v0}, аліас @champion")

    with mlflow.start_run(run_name="nsga2_search"):
        mlflow.set_tags({"git_commit": git_sha(), "data_hash": data_hash})

        def objective(trial: optuna.Trial) -> tuple[float, float]:
            p = {
                "n_estimators": trial.suggest_int("n_estimators", 40, 600),
                "num_leaves": trial.suggest_int("num_leaves", 6, 96),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            }
            with mlflow.start_run(run_name=f"trial_{trial.number:02d}", nested=True):
                m = fit(p)
                error = float(rmse(va[TARGET], m.predict(va[FEATURES])))
                y = (error, request_p95_ms(m, probe))
                mlflow.log_params(p)
                mlflow.log_metrics({"val_rmse": y[0], "p95_ms": y[1]})
            return y

        study = optuna.create_study(
            directions=["minimize", "minimize"],
            sampler=optuna.samplers.NSGAIISampler(population_size=6, seed=42),
        )
        study.optimize(objective, n_trials=N_TRIALS)
        front = sorted(study.best_trials, key=lambda t: t.values[1])
        fast = [t for t in front if t.values[1] <= SLA_MS] or front[:1]
        best = min(fast, key=lambda t: t.values[0])
        print(f"=== 1. Пошук: {N_TRIALS} дослідів, на фронті {len(front)}, бюджет P95 = {SLA_MS} мс")
        for t in front:
            mark = "  <- обрано" if t is best or t.number == best.number else ""
            print(f"  дослід {t.number:2d}: RMSE {t.values[0]:.3f} хв, P95 {t.values[1]:.3f} мс, дерев {t.params['n_estimators']}, листків {t.params['num_leaves']}{mark}")

        model = fit(best.params)
        s_cal = np.abs(ca[TARGET] - model.predict(ca[FEATURES])).to_numpy()
        e_te = (te[TARGET] - model.predict(te[FEATURES])).to_numpy()
        long_ca = (ca["distance_km"] >= LONG_KM).to_numpy().astype(int)
        long_te = (te["distance_km"] >= LONG_KM).to_numpy().astype(int)
        hub_te = te["is_hub"].to_numpy()
        print(f"=== 2. Межі прогнозу: калібрування {len(ca)} поїздок, перевірка {len(te)}: з хабів {int(hub_te.sum())}, довгих (від {LONG_KM:.0f} км) {long_te.sum()}")
        report = {}
        for alpha in (0.2, 0.1, 0.05):
            q = conformal_quantile(s_cal, alpha)
            report[f"{1 - alpha:.0%}"] = r = {"q": q, "all": coverage(e_te, q), "hub": coverage(e_te[hub_te == 1], q), "long": coverage(e_te[long_te == 1], q)}
            print(f"  ціль {1 - alpha:.0%}: межа ±{q:.2f} хв, усі {r['all']:.1%}, хаби {r['hub']:.1%}, довгі {r['long']:.1%}")
        qg = group_quantiles(s_cal, long_ca, 0.1)
        w_g = np.where(long_te == 1, qg[1], qg[0])
        w_a = adaptive_half_widths(s_cal, e_te, 0.1)
        report["mondrian"] = {"q_long": qg[1], "q_other": qg[0], "all": coverage(e_te, w_g), "long": coverage(e_te[long_te == 1], w_g[long_te == 1])}
        report["aci"] = {"mean_width": float(w_a.mean()), "all": coverage(e_te, w_a), "long": coverage(e_te[long_te == 1], w_a[long_te == 1])}
        print(f"  окрема межа: довгі ±{qg[1]:.2f}, решта ±{qg[0]:.2f}; усі {report['mondrian']['all']:.1%}, довгі {report['mondrian']['long']:.1%}")
        print(f"  межа, що підлаштовується: у середньому ±{w_a.mean():.2f}; усі {report['aci']['all']:.1%}, довгі {report['aci']['long']:.1%}")
        print(f"  середня помилка зі знаком: калібрування {(ca[TARGET] - model.predict(ca[FEATURES])).mean():+.2f} хв, перевірка {e_te.mean():+.2f} хв")

        out = Path("artifacts")
        path = out / "bikepulse_eta.skops"
        sha = save_model(model, path)
        bad = unknown_types(path)
        assert not bad, bad
        assert np.allclose(load_model(path).predict(te[FEATURES]), model.predict(te[FEATURES]))
        (out / "conformal.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"=== 3. Файл: {path.name}, {path.stat().st_size / 1024:.0f} КБ, невідомих типів {len(bad)}, SHA-256 {sha[:12]}")

        mlflow.log_params(best.params)
        mlflow.log_metrics({"val_rmse": best.values[0], "p95_ms": best.values[1], "coverage_90": report["90%"]["all"], "coverage_90_long": report["90%"]["long"], "coverage_90_long_own": report["mondrian"]["long"], "test_rmse": float(np.sqrt(np.mean(e_te**2)))})
        mlflow.log_artifacts(str(out), "release")
        v = register(model, tr[FEATURES], "challenger", {"sha256": sha[:12], "data_hash": data_hash})
    m2 = mlflow.sklearn.load_model(f"models:/{MODEL}@challenger")
    print(f"=== 4. Реєстр: {MODEL} версія {v}, аліас @challenger, перший прогноз {m2.predict(te[FEATURES].head(1))[0]:.2f} хв")
    pd.DataFrame([{"n": t.number, "rmse": t.values[0], "p95": t.values[1], **t.params, "front": t in study.best_trials, "best": t.number == best.number} for t in study.trials]).to_csv(out / "trials.csv", index=False)
    np.savez(out / "errors.npz", cal=s_cal, te=e_te, hub=hub_te, long_te=long_te, long_ca=long_ca, aci=w_a, dist=te["distance_km"].to_numpy())
    return report


if __name__ == "__main__":
    main()
