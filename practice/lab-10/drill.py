"""Навчальна аварія на час.

uv run python practice/lab-10/drill.py start     # зібрати сервіс у sandbox і зламати його (номер із паспорта)
uv run python practice/lab-10/drill.py status    # що бачить клієнт; після відновлення зупиняє годинник
"""

import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from service import BOX, handle  # noqa: E402

ZONES = {132: 41.0, 161: 14.0, 236: 11.5}
GOOD = {"base": 2.0, "per_mile": 2.4, "zone_weight": 0.2}
LOG = HERE / "drill_log.json"


def build() -> None:
    shutil.rmtree(BOX, ignore_errors=True)
    (BOX / "backup").mkdir(parents=True)
    put = lambda name, data: (BOX / name).write_text(json.dumps(data), encoding="utf-8")  # noqa: E731
    put("model_v1.json", GOOD)
    put("model_v2.json", {**GOOD, "per_mile": 2.35})
    put("margin.json", {"quantile_q": 6.4})
    put("settings.json", {"model": "model_v2.json", "database": "features.db"})
    (BOX / "backup" / "zone_features.csv").write_text(
        "zone,mean_eta\n" + "".join(f"{z},{v}\n" for z, v in ZONES.items()), encoding="utf-8"
    )
    con = sqlite3.connect(BOX / "features.db")
    con.execute("CREATE TABLE zone_features (zone INTEGER PRIMARY KEY, mean_eta REAL)")
    con.executemany("INSERT INTO zone_features VALUES (?, ?)", ZONES.items())
    con.commit()
    con.close()
    for name in ("model_v1.json", "model_v2.json", "margin.json", "settings.json"):
        shutil.copy(BOX / name, BOX / "backup" / name)


def damage(number: int) -> None:
    if number == 1:
        (BOX / "model_v2.json").unlink()
    elif number == 2:
        (BOX / "margin.json").write_text('{"quantile_q": 6.', encoding="utf-8")
    elif number == 3:
        con = sqlite3.connect(BOX / "features.db")
        con.execute("DROP TABLE zone_features")
        con.commit()
        con.close()
    elif number == 4:
        (BOX / "settings.json").write_text('{"model": "model_v2.json", "database": "feature.db"}', encoding="utf-8")
    else:
        bad = json.dumps({**GOOD, "per_mile": -2.4})
        (BOX / "model_v2.json").write_text(bad, encoding="utf-8")
        (BOX / "backup" / "model_v2.json").write_text(bad, encoding="utf-8")


def probe() -> list[str]:
    """Перевірка зовні: код відповіді та здоровий глузд прогнозу."""
    out = []
    for zone, miles in ((132, 15.0), (161, 2.0), (236, 1.2)):
        code, body = handle(zone, miles)
        want = GOOD["base"] + GOOD["per_mile"] * miles + GOOD["zone_weight"] * ZONES[zone]
        ok = code == 200 and abs(body["eta"] - want) < 2 and body["high"] > body["low"]
        out.append(f"{'OK  ' if ok else 'ЗБІЙ'} зона {zone}, {miles} милі: {code} {body}")
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    if command == "start":
        passport = HERE.parent / "passport.json"
        if len(sys.argv) > 2:
            number = int(sys.argv[2])
        elif passport.exists():
            number = json.loads(passport.read_text(encoding="utf-8"))["incident"]["lab-10"]
        else:
            raise SystemExit("Спершу створіть паспорт: practice/passport.py")
        build()
        damage(number)
        LOG.write_text(json.dumps({"incident": number, "started": time.time()}), encoding="utf-8")
        print("Сервіс зламано, час пішов. Шукайте причину за своїм runbook.")
    lines = probe()
    print("\n".join(lines))
    if command == "status" and LOG.exists():
        log = json.loads(LOG.read_text(encoding="utf-8"))
        if all(x.startswith("OK") for x in lines) and "minutes" not in log:
            log["minutes"] = round((time.time() - log["started"]) / 60, 1)
            LOG.write_text(json.dumps(log), encoding="utf-8")
        if "minutes" in log:
            print(f"Відновлено за {log['minutes']} хв")


if __name__ == "__main__":
    main()
