"""Навчає модель v4 і кладе її в models/. Дані й зерно сталі, тому на будь-якому комп'ютері вийде те саме.

python scripts/build_model.py [тека]
"""
from __future__ import annotations

import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np

from bikepulse.conformal import conformal_quantile
from bikepulse.onnx_export import export
from bikepulse.training import ALL, MONOTONE, abs_errors, clean, distance_limit, fit, load_trips, split

RUN = date(2026, 3, 29)


def main(out: Path) -> None:
    warnings.filterwarnings("ignore")
    out.mkdir(parents=True, exist_ok=True)
    train, test = split(clean(load_trips(RUN)), RUN)
    model = fit(train, ALL, MONOTONE)
    err = abs_errors(model, test)
    half, limit = conformal_quantile(err, 0.10), distance_limit(train)
    meta = {"version": "v4", "run_date": str(RUN), "features": ALL, "mae": float(err.mean()), "half_width_90": half, "distance_max": limit}
    for name in ("champion", "challenger"):
        diff = export(model, test[ALL].to_numpy(dtype=np.float32), out / f"{name}.onnx", meta)
    print(f"v4  MAE {err.mean():.3f} хв  межа ±{half:.2f} хв  до {limit} км  розбіжність {diff:.1e} хв")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "models"))
