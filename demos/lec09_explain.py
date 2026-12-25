"""Звідки взялися 40 хвилин? Внески ознак двома способами. python demos/lec09_explain.py"""
from __future__ import annotations

import time
import warnings
from datetime import date

import numpy as np

from bikepulse.explain import shapley
from bikepulse.onnx_export import open_session, predict
from bikepulse.training import ALL, MONOTONE, clean, fit, load_trips, split

warnings.filterwarnings("ignore")
RUN = date(2026, 3, 29)


def main() -> None:
    from pathlib import Path
    train, test = split(clean(load_trips(RUN)), RUN)
    net = open_session(Path("models/champion.onnx"))
    ask = lambda x: predict(net, x)  # noqa: E731
    back = train[ALL].sample(200, random_state=42).to_numpy(dtype=np.float32)
    row = test[(test.is_hub == 1) & test.hour.between(17, 19)].nlargest(1, "distance_km").iloc[0]
    x = row[ALL].to_numpy(dtype=np.float32)
    base, phi = shapley(ask, x, back)
    y = float(ask(x[None])[0])
    model = fit(train, ALL, MONOTONE)
    tree = model.predict(x[None].astype(float), pred_contrib=True)[0]
    print(f"поїздка: станція {row.station_id:.0f}, {row.distance_km} км, {row.hour:.0f} год, {row.temp_c} °C\n")
    print(f"{'':16}{'значення':>9}{'точно':>9}{'TreeSHAP':>10}")
    print(f"{'середній прогноз':16}{'':>9}{base:9.2f}{tree[-1]:10.2f}")
    for n, v, a, b in zip(ALL, x, phi, tree, strict=False):
        print(f"{n:16}{v:9.1f}{a:+9.2f}{b:+10.2f}")
    print(f"{'разом':16}{'':>9}{base + phi.sum():9.2f}{tree.sum():10.2f}\n{'прогноз моделі':16}{'':>9}{y:9.2f}{y:10.2f}")
    print(f"нев'язка: {abs(base + phi.sum() - y):.1e} хв і {abs(tree.sum() - model.predict(x[None])[0]):.1e} хв")
    t = time.perf_counter()
    for _ in range(50):
        shapley(ask, x, back)
    a = (time.perf_counter() - t) * 20
    t = time.perf_counter()
    for _ in range(50):
        model.predict(x[None].astype(float), pred_contrib=True)
    print(f"час: точно {a:.1f} мс, TreeSHAP {(time.perf_counter() - t) * 20:.1f} мс")


if __name__ == "__main__":
    main()
