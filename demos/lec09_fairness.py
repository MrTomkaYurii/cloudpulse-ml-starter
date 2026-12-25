"""Кому гірше і що з цим робити. python demos/lec09_fairness.py"""
from __future__ import annotations

import json
import warnings
from datetime import date
from pathlib import Path

import numpy as np

from bikepulse.conformal import conformal_quantile
from bikepulse.fairness import audit, disparity
from bikepulse.onnx_export import open_session, predict
from bikepulse.training import ALL, TARGET, clean, load_trips, split

warnings.filterwarnings("ignore")
RUN = date(2026, 3, 29)


def groups(t) -> dict[str, np.ndarray]:
    return {k: v.to_numpy() for k, v in {
        "до 2 км": t.distance_km < 2, "2–5 км": t.distance_km.between(2, 5), "5–8 км": t.distance_km.between(5, 8, inclusive="right"),
        "понад 8 км": t.distance_km > 8, "хаби": t.is_hub == 1, "вечір": t.hour.between(17, 19), "ніч": t.hour < 6}.items()}


def main() -> None:
    from lec08_world import city
    info = json.loads(Path("models/champion.json").read_text(encoding="utf-8"))
    net = open_session(Path("models/champion.onnx"))
    ask = lambda d: predict(net, d[ALL].to_numpy(dtype=np.float32))  # noqa: E731
    exam = split(clean(load_trips(RUN)), RUN)[1]
    exam = exam[exam.distance_km <= info["distance_max"]]
    t = audit(exam[TARGET].to_numpy(), ask(exam), info["half_width_90"], groups(exam))
    print(f"Екзамен, {len(exam)} поїздок, спільна межа ±{info['half_width_90']:.2f} хв\n{t.round(2).to_string()}\nнайгірша до найкращої: {disparity(t):.2f}\n")
    cal, new = city("2026-04-06", 7, seed=7), city("2026-04-13", 7, seed=8)
    cal, new = (d[d.distance_km <= info["distance_max"]] for d in (cal, new))
    e = np.abs(cal[TARGET] - ask(cal)).to_numpy()
    long_cal, long_new = (cal.distance_km > 8).to_numpy(), (new.distance_km > 8).to_numpy()
    one, own = conformal_quantile(e, .1), np.where(long_new, conformal_quantile(e[long_cal], .1), conformal_quantile(e[~long_cal], .1))
    y, p = new[TARGET].to_numpy(), ask(new)
    for title, h in (("одна межа для всіх", np.full(len(new), one)), ("своя межа для довгих", own)):
        a = audit(y, p, h, {"понад 8 км": long_new}, n_boot=10)
        print(f"{title:22} довгі ±{h[long_new][0]:.2f}: у межах {a['у межах'].iloc[0]:.1%}; решта ±{h[~long_new][0]:.2f}: {(np.abs(y - p) <= h)[~long_new].mean():.1%}")


if __name__ == "__main__":
    main()
