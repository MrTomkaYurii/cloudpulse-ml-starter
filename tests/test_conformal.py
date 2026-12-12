"""Tests for Split Conformal Prediction coverage guarantees and artifacts (v0.3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cloudpulse.evaluation.conformal import (
    calibrate_split_conformal,
    evaluate_conformal,
    plot_conformal_diagnostics,
    predict_intervals,
    save_conformal_artifact,
)


def test_split_conformal_finite_sample_coverage_guarantee() -> None:
    """On exchangeable i.i.d. residuals, empirical coverage must stay close to >= 1 - alpha."""
    rng = np.random.default_rng(42)
    y_cal_true = rng.normal(15.0, 4.0, size=2_000)
    y_cal_pred = y_cal_true + rng.normal(0.0, 2.5, size=2_000)

    y_test_true = rng.normal(15.0, 4.0, size=2_000)
    y_test_pred = y_test_true + rng.normal(0.0, 2.5, size=2_000)

    cal = evaluate_conformal(y_cal_true, y_cal_pred, y_test_true, y_test_pred, alpha=0.10)
    assert cal.target_coverage == 0.90
    assert 0.87 <= cal.empirical_coverage <= 0.93
    assert cal.quantile_q > 3.0


def test_conformal_invalid_alpha_and_clipping(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        calibrate_split_conformal(np.array([1.0, 2.0]), np.array([1.0, 2.0]), alpha=1.5)

    low, high = predict_intervals(np.array([1.0, 10.0]), quantile_q=4.0, min_eta=0.5)
    assert low[0] == pytest.approx(0.5)
    assert high[0] == pytest.approx(5.0)

    rng = np.random.default_rng(7)
    yt = rng.normal(15.0, 3.0, size=300)
    yp = yt + rng.normal(0.0, 1.5, size=300)
    c90 = evaluate_conformal(yt[:150], yp[:150], yt[150:], yp[150:], alpha=0.10)
    p_json = save_conformal_artifact(c90, tmp_path / "conf.json")
    assert p_json.exists()

    p_png = tmp_path / "conf.png"
    plot_conformal_diagnostics([c90], c90, p_png)
    assert p_png.exists()
