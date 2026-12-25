"""Чим сьогоднішні запити відрізняються від навчальних. Справжні тривалості тут не потрібні."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Індекс стабільності. Межі кошиків беремо лише з навчальних даних."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) <= bins:  # мало різних значень, наприклад 0 і 1: кожне значення стає кошиком
        values = np.union1d(np.unique(ref), np.unique(cur))
        edges = np.append(values, np.inf) if len(values) <= bins else edges
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.maximum(p, eps), np.maximum(q, eps)  # порожній кошик не має дати нескінченність
    return float(np.sum((q - p) * np.log(q / p)))


def domain_auc(ref: pd.DataFrame, cur: pd.DataFrame, seed: int = 42) -> float:
    """Чи вміє класифікатор відрізнити старі рядки від нових? 0,5 означає «ні»."""
    n = min(len(ref), len(cur))
    x = pd.concat([ref.sample(n, random_state=seed), cur.sample(n, random_state=seed)])
    y = np.repeat([0, 1], n)
    judge = LGBMClassifier(n_estimators=40, max_depth=4, random_state=seed, n_jobs=1, verbose=-1)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(roc_auc_score(y, cross_val_predict(judge, x, y, cv=folds, method="predict_proba")[:, 1]))


def compare(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    """Один рядок на ознаку: PSI, відстань Вассерштейна в одиницях ознаки, KS."""
    rows = []
    for c in ref.columns:
        ks = ks_2samp(ref[c], cur[c])
        rows.append({"feature": c, "psi": psi(ref[c].to_numpy(), cur[c].to_numpy()),
                     "wasserstein": wasserstein_distance(ref[c], cur[c]), "ks": ks.statistic, "p": ks.pvalue})
    return pd.DataFrame(rows).set_index("feature")
