"""Лекція 5: коли ONNX Runtime швидший і чому виграш залежить від розміру пачки."""
from __future__ import annotations

import time
import warnings
from datetime import date
from pathlib import Path

import numpy as np

from bikepulse.onnx_export import export, max_difference, open_session, predict
from bikepulse.training import ALL, BASE, CANDIDATES, clean, fit, load_trips, split

warnings.filterwarnings("ignore")
BATCHES = [1, 4, 16, 64, 256, 1024]


def timer(call, x: np.ndarray, batch: int, seconds: float = 0.25) -> float:
    """Медіана часу одного виклику в мілісекундах."""
    ms, end, i = [], time.perf_counter() + seconds, 0
    while time.perf_counter() < end:
        part = x[i % 500 : i % 500 + batch]
        t = time.perf_counter()
        call(part)
        ms.append((time.perf_counter() - t) * 1000)
        i += 1
    return float(np.median(ms))


def main() -> None:
    train, test = split(clean(load_trips(date(2026, 3, 22))), date(2026, 3, 22))
    x64 = np.tile(test[ALL].to_numpy(), (2, 1))
    x32 = x64.astype(np.float32)
    for name, params in {"same_recipe": BASE, "big_forest": CANDIDATES["big_forest"][1]}.items():
        model = fit(train, ALL, params)
        path = Path(f"artifacts/{name}.onnx")
        diff = export(model, x32, path, {"version": name})
        s = open_session(path)
        d64 = np.abs(model.predict(x64) - predict(s, x32))
        print(f"\n{name}: дерев {params['n_estimators']}, розбіжність float32 {diff:.1e} хв; "
              f"якщо LightGBM дістає float64: {d64.max():.1e} хв, рядків із різницею понад 0,01 хв: {(d64 > 0.01).sum()} з {len(d64)}")
        rows = []
        for b in BATCHES:
            py = np.median([timer(model.predict, x32, b) for _ in range(3)])
            ox = np.median([timer(lambda x: predict(s, x), x32, b) for _ in range(3)])
            rows.append((b, py, ox))
            print(f"  B={b:5}  LightGBM {py:8.3f} мс  ONNX {ox:8.3f} мс  швидше у {py / ox:5.1f} раза")
        b, py, ox = map(np.array, zip(*rows, strict=True))
        for label, y in (("LightGBM", py), ("ONNX", ox)):
            k, a = np.polyfit(b, y, 1, w=1 / y)
            print(f"  {label:9} накладні {a:.3f} мс, один рядок {k:.4f} мс")
    assert max_difference(model, s, x32) < 1e-3


if __name__ == "__main__":
    main()
