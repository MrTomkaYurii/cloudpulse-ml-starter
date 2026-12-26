"""Порівнює дві відповіді помічника на той самий звіт про дрейф: за правилами та від мовної моделі.

uv run python cloud/ask_copilot.py                       # приклад зі зсувом відстані
uv run python cloud/ask_copilot.py --report artifacts/drift_report.json

Адресу, модель і ключ беремо зі змінних LLM_BASE_URL, LLM_MODEL, LLM_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from cloudpulse.llmops.drift_copilot import analyze_drift_incident, compute_groundedness

EXAMPLE = {
    "domain_classifier_auc": 0.74,
    "features": [
        {"feature": "trip_distance", "psi": 0.31, "drifted": True},
        {"feature": "duration_min", "psi": 0.04, "drifted": False},
        {"feature": "passenger_count", "psi": 0.01, "drifted": False},
    ],
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--report", type=Path, help="JSON зі звітом про дрейф")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    payload = json.loads(args.report.read_text(encoding="utf-8")) if args.report else EXAMPLE

    for title, remote in (("За правилами", False), ("Мовна модель", True)):
        t0 = time.perf_counter()
        rep = analyze_drift_incident(payload, use_remote_llm=remote)
        ms = (time.perf_counter() - t0) * 1000
        print(f"\n=== {title}: {rep.provider}, {ms:.0f} мс ===")
        print(f"Серйозність: {rep.severity}; рішення людини потрібне: {rep.requires_human_approval}")
        print(f"Ознаки: {rep.affected_features}; частка справжніх: {compute_groundedness(rep, payload):.2f}")
        for name, items in (("Причини", rep.root_cause_hypotheses), ("Дії", rep.recommended_actions)):
            print(f"{name}:")
            for x in items:
                print(f"  - {x}")
        if remote and rep.provider == "deterministic-grounded":
            print("\nМодель не відповіла, спрацював запасний шлях. Причину наведено в журналі вище.")


if __name__ == "__main__":
    main()
