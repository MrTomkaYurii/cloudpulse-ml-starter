"""Closed-Loop Auto-Retraining Controller with Hysteresis and Cooldown Safety Rails (v0.8)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from loguru import logger

from cloudpulse.monitoring.drift import DriftReport


@dataclass(frozen=True)
class RetrainTriggerDecision:
    """Auditable Closed-Loop trigger decision with Hysteresis and Cooldown guardrails."""

    should_retrain: bool
    reason: str
    cooldown_blocked: bool
    dispatched: bool


def evaluate_retrain_trigger(
    report: DriftReport,
    state_file: Path = Path("artifacts/retrain_state.json"),
    min_drifted_features: int = 2,
    auc_trigger_threshold: float = 0.62,
    cooldown_hours: float = 24.0,
    dry_run: bool = True,
) -> RetrainTriggerDecision:
    """Apply Hysteresis + Cooldown guardrails and optionally dispatch GitHub Actions CT workflow."""
    now = datetime.now(UTC)

    # Check Hysteresis condition
    hysteresis_met = (report.n_drifted_features >= min_drifted_features) or (
        report.domain_classifier_auc >= auc_trigger_threshold
    )
    if not hysteresis_met:
        return RetrainTriggerDecision(
            should_retrain=False,
            reason=(
                f"Hysteresis NOT met: drifted={report.n_drifted_features} (<{min_drifted_features}), "
                f"AUC={report.domain_classifier_auc:.3f} (<{auc_trigger_threshold})"
            ),
            cooldown_blocked=False,
            dispatched=False,
        )

    # Check Cooldown guardrail
    if state_file.exists():
        data = json.loads(state_file.read_text(encoding="utf-8"))
        last_iso = data.get("last_retrain_utc")
        if last_iso:
            last_dt = datetime.fromisoformat(last_iso)
            if now - last_dt < timedelta(hours=cooldown_hours):
                return RetrainTriggerDecision(
                    should_retrain=False,
                    reason=f"Cooldown active (last retrain at {last_iso}, window={cooldown_hours}h)",
                    cooldown_blocked=True,
                    dispatched=False,
                )

    dispatched = False
    if not dry_run:
        gh_token = os.getenv("GITHUB_TOKEN")
        gh_repo = os.getenv("GITHUB_REPOSITORY")
        if gh_token and gh_repo:
            resp = httpx.post(
                f"https://api.github.com/repos/{gh_repo}/dispatches",
                headers={"Authorization": f"Bearer {gh_token}", "Accept": "application/vnd.github+json"},
                json={
                    "event_type": "drift_detected_retrain",
                    "client_payload": {
                        "current_label": report.current_label,
                        "domain_auc": report.domain_classifier_auc,
                    },
                },
                timeout=10.0,
            )
            resp.raise_for_status()
            dispatched = True

    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps({"last_retrain_utc": now.isoformat()}, indent=2), encoding="utf-8")
    logger.warning("Closed-Loop Retrain TRIGGERED (dry_run={}, dispatched={})", dry_run, dispatched)
    return RetrainTriggerDecision(
        should_retrain=True,
        reason=(
            f"DRIFT TRIGGERED: drifted_features={report.n_drifted_features}, "
            f"DomainClf AUC={report.domain_classifier_auc:.4f}"
        ),
        cooldown_blocked=False,
        dispatched=dispatched,
    )
