"""Online A/B & Shadow analytics with Sample Ratio Mismatch (SRM chi-square) check (v0.6)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chisquare

from cloudpulse.serving.db import PredictionLogStore


def compute_srm_check(
    n_champion: int,
    n_challenger: int,
    expected_challenger_ratio: float = 0.20,
) -> dict[str, Any]:
    """Run Pearson chi-square test for Sample Ratio Mismatch (SRM) on Canary traffic split."""
    total = n_champion + n_challenger
    if total < 20 or not (0.0 < expected_challenger_ratio < 1.0):
        return {"srm_checked": False, "p_value": None, "srm_detected": False}

    exp_chall = total * expected_challenger_ratio
    exp_champ = total * (1.0 - expected_challenger_ratio)
    _, p_val = chisquare([n_champion, n_challenger], f_exp=[exp_champ, exp_chall])
    return {
        "srm_checked": True,
        "p_value": round(float(p_val), 4),
        "srm_detected": bool(p_val < 0.01),
    }


def build_ab_report(
    log_store: PredictionLogStore,
    expected_canary_ratio: float = 0.20,
    limit: int = 5000,
) -> dict[str, Any]:
    """Aggregate live @champion vs @challenger metrics, shadow diffs, and SRM status."""
    rows = log_store.fetch_recent(limit=limit)
    if not rows:
        return {"total_logs": 0, "champion": {}, "challenger": {}, "shadow_diff": {}, "srm": {}}

    champ_live = [r for r in rows if r["model_alias"] == "champion" and r["is_shadow"] == 0]
    chall_live = [r for r in rows if r["model_alias"] == "challenger" and r["is_shadow"] == 0]
    chall_shadow = [r for r in rows if r["is_shadow"] == 1]

    def _stats(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"count": 0}
        lats = np.array([float(r["latency_ms"]) for r in items])
        preds = np.array([float(r["y_pred"]) for r in items])
        return {
            "count": len(items),
            "p50_latency_ms": round(float(np.percentile(lats, 50)), 3),
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 3),
            "mean_pred_eta_min": round(float(preds.mean()), 3),
        }

    # Compute paired shadow prediction differences by shared request_id
    champ_by_req = {r["request_id"]: float(r["y_pred"]) for r in champ_live}
    diffs = [
        abs(float(r["y_pred"]) - champ_by_req[r["request_id"]])
        for r in chall_shadow
        if r["request_id"] in champ_by_req
    ]
    shadow_stats: dict[str, Any] = {"paired_count": len(diffs)}
    if diffs:
        d_arr = np.asarray(diffs)
        shadow_stats["mean_abs_diff_min"] = round(float(d_arr.mean()), 4)
        shadow_stats["p95_abs_diff_min"] = round(float(np.percentile(d_arr, 95)), 4)

    # Champion rows that have a shadow pair belong to shadow mode, not to the canary split
    shadow_ids = {r["request_id"] for r in chall_shadow}
    canary_champ = [r for r in champ_live if r["request_id"] not in shadow_ids]
    if len(chall_live) == 0 and len(chall_shadow) > 0:
        srm: dict[str, Any] = {
            "srm_checked": False,
            "p_value": None,
            "srm_detected": False,
            "reason": "shadow_mode_only",
        }
    else:
        srm = compute_srm_check(len(canary_champ), len(chall_live), expected_canary_ratio)
    return {
        "total_logs": len(rows),
        "champion": _stats(champ_live),
        "challenger_live": _stats(chall_live),
        "challenger_shadow": _stats(chall_shadow),
        "shadow_diff": shadow_stats,
        "srm": srm,
    }
