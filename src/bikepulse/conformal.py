"""Конформні інтервали: межі прогнозу з гарантією покриття (лекція 3)."""
from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """k-та за величиною помилка, k = ceil((n + 1)(1 - alpha)). Якщо k > n, межі немає."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = math.ceil(round((len(s) + 1) * (1 - alpha), 9))
    return float(s[k - 1]) if k <= len(s) else math.inf


def coverage(errors: np.ndarray, half_width: float | np.ndarray) -> float:
    """Частка поїздок, у яких факт потрапив у межі."""
    return float(np.mean(np.abs(errors) <= half_width))


def group_quantiles(scores: np.ndarray, groups: np.ndarray, alpha: float) -> dict[int, float]:
    """Mondrian: власна межа для кожної групи."""
    return {int(g): conformal_quantile(scores[groups == g], alpha) for g in np.unique(groups)}


def adaptive_half_widths(
    cal_scores: np.ndarray, test_errors: np.ndarray, alpha: float, gamma: float = 0.02, window: int = 500
) -> np.ndarray:
    """ACI: після кожної поїздки трохи змінюємо alpha, а межу рахуємо за останнім вікном помилок."""
    history = list(np.abs(cal_scores))
    a, widths = alpha, []
    for err in np.abs(test_errors):
        q = conformal_quantile(np.array(history[-window:]), min(max(a, 0.001), 0.999))
        q = q if math.isfinite(q) else max(history[-window:])
        widths.append(q)
        a += gamma * (alpha - float(err > q))
        history.append(err)
    return np.array(widths)
