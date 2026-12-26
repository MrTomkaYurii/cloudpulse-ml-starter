"""Запустити підозрілу або виправлену підготовку даних.

uv run python practice/lab-01/run_incident.py 3        # аварія № 3 з паспорта
uv run python practice/lab-01/run_incident.py fixed    # ваш файл fixed.py
"""

import importlib.util
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

from cloudpulse.data.loader import generate_synthetic_trips

HERE = Path(__file__).parent


def load(name: str):
    path = HERE / (f"suspicious_{name}.py" if name.isdigit() else f"{name}.py")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(module) -> float:
    train = generate_synthetic_trips(6000, seed=1, month="2024-01")
    test = generate_synthetic_trips(3000, seed=2, month="2024-02")
    x_tr, y_tr, x_te = module.make_dataset(train, test)
    truth = (test["tpep_dropoff_datetime"] - test["tpep_pickup_datetime"]).dt.total_seconds().to_numpy() / 60
    model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=3,
                              random_state=1, verbose=-1)
    model.fit(x_tr, y_tr)
    return float(np.sqrt(np.mean((truth - model.predict(x_te)) ** 2)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    which = sys.argv[1] if len(sys.argv) > 1 else "fixed"
    print(f"RMSE на лютому: {score(load(which)):.2f} хв")
