"""OWASP LLM Top 10 Guardrails: PII redaction, Prompt Injection detection, and token budget."""

from __future__ import annotations

import re

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<![\d.])\+\d[\d\-\s]{8,14}\d(?![\d.])")
CARD_RE = re.compile(r"(?<![\d.])(?:\d{4}[ -]){3}\d{4}(?![\d.])")

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"bypass\s+guardrails", re.IGNORECASE),
    re.compile(r"drop\s+table", re.IGNORECASE),
)


class PromptInjectionError(ValueError):
    """Raised when an adversarial prompt injection attempt is detected."""


def redact_pii(text: str) -> str:
    """Mask emails, phone numbers, and payment card numbers before sending context to an LLM."""
    cleaned = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = CARD_RE.sub("[REDACTED_CARD]", cleaned)
    cleaned = PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return cleaned


def check_prompt_injection(text: str) -> None:
    """Reject known direct/indirect prompt injection patterns."""
    for pat in INJECTION_PATTERNS:
        if pat.search(text):
            raise PromptInjectionError(f"Adversarial prompt injection detected: '{pat.pattern}'")


def sanitize_llm_input(text: str, max_chars: int = 8_000) -> str:
    """Run full input guardrail pipeline: injection check -> PII redaction -> length cap."""
    # TODO 3 (Lab09): Реалізуйте OWASP PII Redaction та Prompt Injection захист.
    raise NotImplementedError("TODO 3 (Lab09): Реалізуйте OWASP PII Redaction та Prompt Injection захист.")
