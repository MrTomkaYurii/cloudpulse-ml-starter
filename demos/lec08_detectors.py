"""Сім тижнів, п'ять приладів: хто що помітить? python demos/lec08_detectors.py"""
from __future__ import annotations

import json
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import onnxruntime as ort
from lec08_world import WORLDS, city

from bikepulse.monitoring.drift import compare, domain_auc
from bikepulse.training import ALL, clean, load_trips, split

warnings.filterwarnings("ignore")
RUN = date(2026, 3, 29)


def main(models: Path = Path("models")) -> None:
    ref, _ = split(clean(load_trips(RUN)), RUN)
    info = json.loads((models / "champion.json").read_text(encoding="utf-8"))
    net = ort.InferenceSession(str(models / "champion.onnx"))
    print(f"{'тиждень':26}{'PSI':>7}  {'ознака':12}{'KS p':>8}{'AUC':>7}{'відмов':>8}{'похибка':>9}{'у межах':>9}")
    for name, change in WORLDS.items():
        cur = city("2026-04-06", 7, seed=7, **change)
        ok = cur["temp_c"].between(-35, 50) & (cur["distance_km"] <= info["distance_max"])
        t = compare(ref[ALL], cur[ALL])
        good = cur[ok]
        y = net.run(None, {"x": good[ALL].to_numpy(dtype=np.float32)})[0].ravel()
        err = np.abs(good["duration_min"] - y)
        print(f"{name:26}{t.psi.max():7.3f}  {t.psi.idxmax():12}{t.p.min():8.0e}{domain_auc(ref[ALL], cur[ALL]):7.3f}{1 - ok.mean():8.1%}"
              f"{err.mean():9.2f}{(err <= info['half_width_90']).mean():9.1%}")


if __name__ == "__main__":
    main()
