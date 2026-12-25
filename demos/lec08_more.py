"""Дрібні досліди лекції 7: шум вікон, вихідні, великі вибірки, на чому перенавчати. python demos/lec08_more.py <назва>"""
from __future__ import annotations

import sys
import warnings
from datetime import date

import numpy as np
import pandas as pd
from lec08_world import city
from scipy.stats import ks_2samp, wasserstein_distance

from bikepulse.monitoring.drift import compare, domain_auc, psi
from bikepulse.training import ALL, MONOTONE, TARGET, clean, fit, load_trips, split

warnings.filterwarnings("ignore")
RUN = date(2026, 3, 29)
REF, _ = split(clean(load_trips(RUN)), RUN)


def noise() -> None:
    """Звичайні доби проти всього березня і проти таких самих днів."""
    for title, same in (("проти всього березня", False), ("проти днів того самого типу", True)):
        out = []
        for d in range(14):
            cur = city(str(date(2026, 4, 6 + d)), 1, seed=d)
            ref = REF[REF["is_weekend"] == cur["is_weekend"].iloc[0]] if same else REF
            out.append((compare(ref[ALL], cur[ALL]).psi.max(), domain_auc(ref[ALL], cur[ALL])))
        p, a = np.array(out).T
        print(f"{title}: PSI найбільший {p.max():.3f}, AUC від {a.min():.2f} до {a.max():.2f}, тривог {((p > .25) | (a > .7)).sum()} із 14")


def big() -> None:
    """Той самий крихітний зсув на 20 метрів, дедалі більша вибірка."""
    rng = np.random.default_rng(1)
    for n in (1_000, 10_000, 100_000, 1_000_000):
        a, b = rng.lognormal(1, .55, n), rng.lognormal(1, .55, n) + .02
        k = ks_2samp(a, b)
        print(f"{n:>9} поїздок: p = {k.pvalue:8.1e}   PSI = {psi(a, b):.4f}   Вассерштейн = {wasserstein_distance(a, b) * 1000:3.0f} м")


def window() -> None:
    """Міст закрили 13 квітня. Минуло дві доби. На чому вчити нову модель?"""
    march = clean(load_trips(RUN))
    april = city("2026-04-06", 7, seed=7)
    new = city("2026-04-13", 2, seed=8, bridge=7)
    exam = city("2026-04-15", 3, seed=9, bridge=7)
    old = fit(split(march, RUN)[0], ALL, MONOTONE)
    e0 = np.abs(exam[TARGET] - old.predict(exam[ALL]))
    print(f"чинна модель: {e0.mean():.2f} хв, на станціях 11-20: {e0[exam.station_id.between(11, 20)].mean():.2f}")
    for title, parts in (("увесь березень і квітень", [march, april, new]), ("останні 9 діб", [april, new]), ("лише 2 доби після закриття", [new])):
        tr = pd.concat(parts)
        e = np.abs(exam[TARGET] - fit(tr, ALL, MONOTONE).predict(exam[ALL]))
        print(f"{title:28} {len(tr):6} поїздок: {e.mean():.2f} хв, на станціях 11-20: {e[exam.station_id.between(11, 20)].mean():.2f}")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
