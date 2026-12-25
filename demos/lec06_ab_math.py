"""Лекція 5, частина 2: чотири перевірки, які легко зробити симуляцією."""
from __future__ import annotations

import random

import numpy as np

from bikepulse.serving.ab_report import check_srm
from bikepulse.serving.router import sticky_bucket

SALT = "bikepulse_v06"
rng = np.random.default_rng(42)


def switching(requests: int = 5, riders: int = 10_000) -> None:
    random.seed(42)
    mixed = sum(len({random.random() < 0.2 for _ in range(requests)}) > 1 for _ in range(riders))
    print(f"1. random() на кожен запит: обидві моделі побачать {mixed} клієнтів із {riders} ({mixed / riders:.0%})")


def buckets(n: int = 10_000) -> None:
    b = np.array([sticky_bucket(f"rider_{i}", SALT) for i in range(n)])
    k = int((b < 0.2).sum())
    g10, g20, g50 = (set(np.flatnonzero(b < r)) for r in (0.1, 0.2, 0.5))
    other = np.array([sticky_bucket(f"rider_{i}", "other_test") for i in range(n)]) < 0.2
    srm = check_srm(n - k, k, 0.2)
    print(f"2. SHA-256: у групу 20% потрапили {k} із {n}, хі-квадрат {srm['chi2']}, p = {srm['p_value']:.2f}")
    print(f"   група 10% лежить у групі 20%: {g10 <= g20}, група 20% у групі 50%: {g20 <= g50}")
    print(f"   інша сіль: спільних клієнтів {int((other & (b < 0.2)).sum())}, за випадкового збігу було б 400")


def unit(tests: int = 2000, clients: int = 2000) -> None:
    """Розподіл справний. Скільки разів перевірка дарма закричить, якщо рахувати запити, а не людей?"""
    rides = 1 + rng.geometric(0.1, size=clients)  # частина людей їздить дуже часто
    by_client = by_request = 0
    for _ in range(tests):
        new = rng.random(clients) < 0.2
        by_client += check_srm(int((~new).sum()), int(new.sum()), 0.2)["broken"]
        by_request += check_srm(int(rides[~new].sum()), int(rides[new].sum()), 0.2)["broken"]
    print(f"3. Хибні тривоги SRM: рахуємо людей {by_client / tests:.1%}, рахуємо запити {by_request / tests:.1%}")


def peeking(tests: int = 2000, days: int = 14, per_day: int = 300) -> None:
    """Моделі однакові. Скільки разів ми оголосимо переможця?"""
    d = rng.normal(0, 1, size=(tests, 2, days, per_day))
    csum = d.sum(axis=3).cumsum(axis=2)
    n = per_day * np.arange(1, days + 1)
    z = (csum[:, 0] - csum[:, 1]) / np.sqrt(2 * n)
    print(f"4. Хибні перемоги: дивимось раз у кінці {np.mean(np.abs(z[:, -1]) > 1.96):.1%}, "
          f"щодня впродовж {days} днів {np.mean((np.abs(z) > 1.96).any(axis=1)):.1%}")


def size(sigma: float = 1.40) -> None:
    for mde in (0.20, 0.13, 0.05):
        n = 2 * (1.96 + 0.84) ** 2 * sigma**2 / mde**2
        print(f"5. Щоб помітити {mde:.2f} хв, треба {n:,.0f} поїздок у кожній групі".replace(",", " "))


if __name__ == "__main__":
    switching()
    buckets()
    unit()
    peeking()
    size()
