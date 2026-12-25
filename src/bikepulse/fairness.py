"""Кому модель служить гірше: похибка, зсув і чесність меж у кожній групі поїздок (лекція 7)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def audit(y: np.ndarray, pred: np.ndarray, half: float | np.ndarray, groups: dict[str, np.ndarray], n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Один рядок на групу. diff показує різницю похибки групи й решти, ci дає її 95% інтервал."""
    rng, e, rows = np.random.default_rng(seed), np.abs(y - pred), []
    for name, g in groups.items():
        a, b = e[g], e[~g]
        boot = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append({"група": name, "поїздок": int(g.sum()), "похибка": a.mean(), "зсув": (pred - y)[g].mean(),
                     "у межах": (e <= half)[g].mean(), "різниця": a.mean() - b.mean(), "від": lo, "до": hi})
    return pd.DataFrame(rows).set_index("група")


def disparity(table: pd.DataFrame) -> float:
    """У скільки разів найгірша група гірша за найкращу."""
    return float(table["похибка"].max() / table["похибка"].min())
