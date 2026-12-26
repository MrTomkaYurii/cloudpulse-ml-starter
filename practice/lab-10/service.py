"""Маленький сервіс для навчальної аварії. Читає все з теки sandbox. Код справний, його не змінюють."""

import json
import sqlite3
from pathlib import Path

BOX = Path(__file__).parent / "sandbox"


def handle(zone: int, distance: float) -> tuple[int, dict]:
    """Відповісти на запит так, як це бачить клієнт: код і тіло. Подробиці йдуть у журнал."""
    try:
        settings = json.loads((BOX / "settings.json").read_text(encoding="utf-8"))
        model = json.loads((BOX / settings["model"]).read_text(encoding="utf-8"))
        margin = json.loads((BOX / "margin.json").read_text(encoding="utf-8"))["quantile_q"]
        db = BOX / settings["database"]
        if not db.exists():
            raise FileNotFoundError(f"database {settings['database']}")
        with sqlite3.connect(db) as con:
            row = con.execute("SELECT mean_eta FROM zone_features WHERE zone = ?", (zone,)).fetchone()
        eta = model["base"] + model["per_mile"] * distance + model["zone_weight"] * row[0]
        return 200, {"eta": round(eta, 1), "low": round(eta - margin, 1), "high": round(eta + margin, 1)}
    except Exception as exc:  # noqa: BLE001
        with (BOX / "service.log").open("a", encoding="utf-8") as fh:
            fh.write(f"ERROR {type(exc).__name__}: {exc}\n")
        return 500, {"detail": "Internal Server Error"}
