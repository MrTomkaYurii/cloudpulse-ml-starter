"""Хто отримає нову модель: сталий розподіл клієнтів (лекція 5, частина 2)."""
from __future__ import annotations

import hashlib
from typing import Literal

Mode = Literal["single", "shadow", "canary"]
Name = Literal["champion", "challenger"]


def sticky_bucket(client_id: str, salt: str) -> float:
    """Те саме число від 0 до 1 для того самого клієнта, на будь-якому сервері."""
    digest = hashlib.sha256(f"{salt}:{client_id}".encode()).hexdigest()
    return int(digest[:16], 16) / 16**16


def assign(client_id: str, mode: Mode, ratio: float, salt: str) -> Name:
    """У тіньовому режимі всі отримують чинну модель."""
    if mode == "canary" and sticky_bucket(client_id, salt) < ratio:
        return "challenger"
    return "champion"
