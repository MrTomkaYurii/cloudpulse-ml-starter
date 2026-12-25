"""Лекція 5: дві моделі минулої лекції стають файлами ONNX із паспортом."""
from __future__ import annotations

import warnings
from datetime import date
from pathlib import Path

import numpy as np

from bikepulse.conformal import conformal_quantile
from bikepulse.onnx_export import export
from bikepulse.registry import save_model
from bikepulse.training import ALL, BASE, abs_errors, clean, fit, load_trips, split

warnings.filterwarnings("ignore")
OUT = Path("models")


def build(name: str, version: str, run_date: date) -> None:
    train, test = split(clean(load_trips(run_date)), run_date)
    model = fit(train, ALL, BASE)
    err = abs_errors(model, test)
    half = conformal_quantile(err, 0.10)
    meta = {"version": version, "run_date": str(run_date), "features": ALL, "mae": float(err.mean()), "half_width_90": half}
    diff = export(model, test[ALL].to_numpy(dtype=np.float32), OUT / f"{name}.onnx", meta)
    save_model(model, OUT / f"{name}.skops")  # для порівняння з наївним сервісом
    size = (OUT / f"{name}.onnx").stat().st_size / 1e6
    print(f"{name:10} {version}  MAE {err.mean():.3f} хв  межа ±{half:.2f} хв  файл {size:.2f} МБ  розбіжність {diff:.1e} хв")


if __name__ == "__main__":
    build("champion", "v2", date(2026, 3, 22))
    build("challenger", "v3", date(2026, 3, 29))
