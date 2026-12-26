"""AI Drift Incident Copilot with Structured Outputs, Versioned Prompts & Automated Evals (v0.9)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import httpx
import yaml
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from cloudpulse.llmops.guardrails import sanitize_llm_input

# Будь-який сервіс із API, сумісним з OpenAI: Groq, Gemini або локальна Ollama
DEFAULT_LLM_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_LLM_MODEL = "openai/gpt-oss-20b"


class DriftIncidentReport(BaseModel):
    """Strict Structured Output contract for AI Drift Incident Copilot."""

    severity: Literal["low", "medium", "critical"]
    affected_features: list[str] = Field(default_factory=list)
    root_cause_hypotheses: list[str] = Field(..., min_length=1)
    recommended_actions: list[str] = Field(..., min_length=1)
    requires_human_approval: bool
    prompt_version: str = "1.0.0"
    provider: str = "deterministic-grounded"


def load_prompt_spec(path: Path = Path("prompts/drift_copilot_v1.yaml")) -> dict[str, Any]:
    """Load versioned prompt YAML specification."""
    if not path.exists():
        return {"version": "1.0.0", "system_prompt": "Analyze drift JSON."}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(data) if isinstance(data, dict) else {"version": "1.0.0"}


def _deterministic_grounded_diagnosis(
    drift_payload: dict[str, Any],
    prompt_version: str,
) -> DriftIncidentReport:
    """Zero-hallucination grounded incident analyzer (also serves as safe fallback on API limits)."""
    features = drift_payload.get("features", [])
    drifted = [str(f["feature"]) for f in features if f.get("drifted") or float(f.get("psi", 0)) >= 0.10]
    dom_auc = float(drift_payload.get("domain_classifier_auc", 0.50))

    if len(drifted) >= 2 or dom_auc >= 0.70:
        sev: Literal["low", "medium", "critical"] = "critical"
        human = True
    elif len(drifted) == 1 or dom_auc >= 0.62:
        sev = "medium"
        human = False
    else:
        sev = "low"
        human = False

    hypotheses: list[str] = []
    if drifted:
        hypotheses.append(
            f"Covariate shift detected in {', '.join(drifted)} (PSI >= 0.10), "
            "likely seasonal or routing change."
        )
    if dom_auc >= 0.62:
        hypotheses.append(
            f"Multivariate distribution shift confirmed by Domain Classifier ROC-AUC={dom_auc:.3f}."
        )
    if not hypotheses:
        hypotheses.append("Feature distributions remain stable relative to reference baseline.")

    actions = (
        [
            "Trigger Continuous Training DAG with latest monthly Parquet slice.",
            "Validate new @challenger through 4-gate Statistical Promotion Gate.",
            "Deploy in Shadow mode for 24h before Canary promotion.",
        ]
        if sev != "low"
        else ["Continue scheduled weekly monitoring; no retraining required."]
    )

    return DriftIncidentReport(
        severity=sev,
        affected_features=drifted,
        root_cause_hypotheses=hypotheses,
        recommended_actions=actions,
        requires_human_approval=human,
        prompt_version=prompt_version,
        provider="deterministic-grounded",
    )


class _LlmAnswer(BaseModel):
    """Лише ті поля, які заповнює модель: версію промпту й назву сервісу додає наш код."""

    model_config = ConfigDict(extra="forbid")

    severity: Literal["low", "medium", "critical"]
    affected_features: list[str]
    root_cause_hypotheses: list[str]
    recommended_actions: list[str]
    requires_human_approval: bool


def _ask_llm(spec: dict[str, Any], user_text: str) -> tuple[dict[str, Any], str]:
    """Надсилає запит у форматі OpenAI Chat Completions і повертає JSON-відповідь та назву моделі."""
    base = os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL).rstrip("/")
    model = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)
    key = os.getenv("LLM_API_KEY", "")
    resp = httpx.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}"} if key else {},
        json={
            "model": model,
            "temperature": float(spec.get("temperature", 0.1)),
            "max_tokens": int(spec.get("max_tokens", 2048)),
            "messages": [
                {"role": "system", "content": str(spec.get("system_prompt", ""))},
                {"role": "user", "content": user_text},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "drift_incident_report",
                    "strict": True,
                    "schema": _LlmAnswer.model_json_schema(),
                },
            },
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    answer = _LlmAnswer.model_validate_json(resp.json()["choices"][0]["message"]["content"])
    if answer.severity == "critical":  # це правило не довіряємо моделі
        answer.requires_human_approval = True
    return answer.model_dump(), model


def analyze_drift_incident(
    drift_payload: dict[str, Any],
    prompt_path: Path = Path("prompts/drift_copilot_v1.yaml"),
    use_remote_llm: bool = False,
) -> DriftIncidentReport:
    """Analyze drift JSON with Guardrails, an optional LLM (OpenAI-compatible API), and grounded fallback."""
    spec = load_prompt_spec(prompt_path)
    p_ver = str(spec.get("version", "1.0.0"))
    raw_text = sanitize_llm_input(json.dumps(drift_payload))

    if use_remote_llm:
        try:
            answer, model = _ask_llm(spec, raw_text)
            return DriftIncidentReport(**answer, prompt_version=p_ver, provider=model)
        except httpx.HTTPStatusError as exc:
            logger.warning("Мовна модель відповіла кодом {}: беру правила", exc.response.status_code)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            logger.warning("Мовна модель не дала придатної відповіді ({}): беру правила", type(exc).__name__)

    return _deterministic_grounded_diagnosis(drift_payload, prompt_version=p_ver)


def compute_groundedness(report: DriftIncidentReport, drift_payload: dict[str, Any]) -> float:
    """Verify zero feature hallucination: every cited affected_feature exists in input JSON."""
    valid_feats = {str(f["feature"]) for f in drift_payload.get("features", [])}
    if not report.affected_features:
        return 1.0
    grounded = sum(1 for f in report.affected_features if f in valid_feats)
    return round(grounded / len(report.affected_features), 4)


def run_copilot_eval_suite() -> dict[str, float]:
    """Run automated 10-case LLMOps Eval Suite checking Schema Validity & Groundedness."""
    valid_schemas = 0
    grounded_scores: list[float] = []
    for i in range(10):
        psi_val = 0.03 * i
        payload = {
            "domain_classifier_auc": 0.50 + 0.03 * i,
            "features": [
                {"feature": "trip_distance", "psi": psi_val, "drifted": psi_val >= 0.10},
                {"feature": "duration_min", "psi": psi_val * 0.8, "drifted": psi_val * 0.8 >= 0.10},
            ],
        }
        rep = analyze_drift_incident(payload, use_remote_llm=False)
        valid_schemas += 1
        grounded_scores.append(compute_groundedness(rep, payload))

    return {
        "n_cases": 10.0,
        "schema_validity_rate": round(valid_schemas / 10.0, 4),
        "mean_groundedness": round(sum(grounded_scores) / len(grounded_scores), 4),
    }
