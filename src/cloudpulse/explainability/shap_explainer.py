"""Exact TreeSHAP explainability using LightGBM native pred_contrib (<1ms per request, v0.9)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LocalSHAPExplanation:
    """Local TreeSHAP explanation satisfying Local Accuracy: base + sum(shap) == prediction."""

    base_value: float
    prediction: float
    local_accuracy_error: float
    top_factors: list[dict[str, float | str]]


def explain_single_prediction(
    lgb_model: Any,
    x_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 5,
) -> LocalSHAPExplanation:
    """Compute exact TreeSHAP contributions via LightGBM native C++ pred_contrib=True."""
    # TODO 1 (Lab09): Реалізуйте Native TreeSHAP із перевіркою Local Accuracy (< 1e-4).
    raise NotImplementedError("TODO 1 (Lab09): Реалізуйте Native TreeSHAP із перевіркою Local Accuracy (< 1e-4).")


def compute_global_shap_importance(
    lgb_model: Any,
    x_sample: np.ndarray,
    feature_names: list[str],
) -> list[tuple[str, float]]:
    """Compute mean(|SHAP|) global feature importance across a validation sample."""
    mat = np.asarray(x_sample, dtype=np.float32)
    contrib = np.asarray(lgb_model.predict(mat, pred_contrib=True), dtype=np.float64)[:, :-1]
    mean_abs = np.mean(np.abs(contrib), axis=0)
    pairs = [(name, round(float(val), 4)) for name, val in zip(feature_names, mean_abs, strict=True)]
    return sorted(pairs, key=lambda kv: kv[1], reverse=True)
