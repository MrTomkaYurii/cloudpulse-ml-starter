"""Навмисно зіпсований файл: що побачать Ruff і Mypy ще до запуску."""

import json

SLA_MS: float = 10.0


def fits_sla(p95_ms: float) -> bool:
    return p95_ms <= SLA_MS


ok = fits_sla("5.97")
print("Вкладаємося в SLA:", okay)
