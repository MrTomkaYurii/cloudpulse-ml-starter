"""Паспорт студента: власні місяці, район, межі та номер аварії для кожної лабораторної.

Запуск:  uv run python practice/passport.py "Прізвище Ім'я" "група"
Паспорт залежить лише від імені та групи, тому на будь-якому комп'ютері він однаковий.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

MONTHS = [f"{y}-{m:02d}" for y in (2023, 2024) for m in range(1, 13)]
CLUSTERS: dict[str, list[int]] = {
    "аеропорти JFK і LaGuardia": [132, 138],
    "Верхній Іст-Сайд і Вест-Сайд": [236, 237, 238, 239, 142],
    "центр Мангеттена": [161, 162, 164, 186, 230],
    "нижній Мангеттен": [13, 87, 88, 211, 231],
    "Гарлем": [41, 42, 74, 75, 166],
}


def _number(key: str, size: int) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16) % size


def make_passport(name: str, group: str) -> dict[str, object]:
    """Скласти паспорт за іменем і групою."""
    who = " ".join(f"{name} {group}".lower().replace("’", "'").split())
    start = _number(who + "|month", len(MONTHS) - 4)
    cluster = list(CLUSTERS)[_number(who + "|cluster", len(CLUSTERS))]
    return {
        "student": f"{name}, {group}",
        "train_month": MONTHS[start],
        "val_month": MONTHS[start + 1],
        "future_month": MONTHS[start + 4],
        "cluster_name": cluster,
        "cluster_zones": CLUSTERS[cluster],
        "coverage": [0.80, 0.85, 0.90, 0.95][_number(who + "|coverage", 4)],
        "seed": 100 + _number(who + "|seed", 900),
        "incident": {f"lab-{n:02d}": 1 + _number(f"{who}|lab-{n:02d}", 5) for n in range(1, 11)},
    }


def load_passport(path: str | Path = "practice/passport.json") -> dict[str, object]:
    """Прочитати збережений паспорт."""
    data: dict[str, object] = json.loads(Path(path).read_text(encoding="utf-8"))
    return data


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit('Приклад: uv run python practice/passport.py "Шевченко Олена" "441"')
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    text = json.dumps(make_passport(sys.argv[1], sys.argv[2]), ensure_ascii=False, indent=2)
    Path(__file__).with_name("passport.json").write_text(text, encoding="utf-8")
    print(text)
