"""Скільки коштує сервіс і коли сервер дешевший за хмару без серверів (лекція 7).

Тарифи Cloud Run: офіційна сторінка, зона us-central1, оплата за запити, 25.12.2026.
Сервер e2-small: 12,23 USD на місяць за каталогом gcloud-compute.com, та сама зона і дата.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

MONTH_S = 30 * 24 * 3600


@dataclass(frozen=True)
class CloudRun:
    cpu: float = 0.000024  # USD за секунду одного ядра під час роботи
    idle_cpu: float = 0.0000025  # та сама секунда, коли копія чекає (min_instance_count)
    gib: float = 0.0000025  # USD за секунду одного гібібайта
    million: float = 0.40  # USD за мільйон запитів
    free_cpu_s: float = 180_000
    free_gib_s: float = 360_000
    free_requests: float = 2_000_000


def run_cost(requests: float, ms: float, gib: float = 0.5, together: float = 1, warm: int = 0, free: bool = True, t: CloudRun = CloudRun()) -> float:
    """Місячний рахунок. Час копії округлюють угору до 100 мс, together запитів ділять його між собою."""
    busy = requests / together * ceil(ms / 100) / 10
    f = 1 if free else 0
    active = max(0, busy - f * t.free_cpu_s) * t.cpu + max(0, busy * gib - f * t.free_gib_s) * t.gib
    waiting = max(0, warm * MONTH_S - busy) * (t.idle_cpu + gib * t.gib)
    return active + waiting + max(0, requests - f * t.free_requests) / 1e6 * t.million


def breakeven(server: float, **kw: float) -> float:
    """Скільки запитів на місяць коштують стільки ж, скільки сервер."""
    lo, hi = 0.0, 1e10
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if run_cost(mid, **kw) < server else (lo, mid)
    return lo


def replicas(peak_rps: float, one_rps: float, load: float = 0.75, spare: int = 1) -> int:
    """Скільки копій треба: пік, поділений на безпечне навантаження однієї, і запасна."""
    return ceil(peak_rps / (one_rps * load)) + spare


def error_budget_minutes(slo: float, days: int = 30) -> float:
    """Скільки хвилин на місяць сервіс має право не працювати."""
    return (1 - slo) * days * 24 * 60
