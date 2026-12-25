"""Лекція 6: садимо в копію проєкту десять помилок по одній і дивимося, який рівень їх помітить.

python demos/lec07_bug_hunt.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP, JOURNAL, TRAIN = (f"src/bikepulse/{x}.py" for x in ("serving/app", "serving/journal", "training"))
BUGS = [
    ("описка в назві змінної", APP, "eta_min=round(y, 2), low_90", "eta_min=round(yy, 2), low_90"),
    ("частка канарки лишилася текстом", APP, 'float(os.getenv("CANARY_RATIO", "0"))', 'os.getenv("CANARY_RATIO", "0")'),
    ("час не переведено в київський", APP, ".start_at.astimezone(CITY)", ".start_at"),
    ("одна погана записка губить пачку", JOURNAL, "if len(rows) == 1:", "if rows:"),
    ("переплутано відстань і температуру", APP, "trip.distance_km, local.hour, weekend, trip.temp_c", "trip.temp_c, local.hour, weekend, trip.distance_km"),
    ("навчили на метрах", TRAIN, "return lgb.LGBMRegressor", "df = df.assign(distance_km=df.distance_km * 1000)\n    return lgb.LGBMRegressor"),
    ("забули правило «довше не швидше»", TRAIN, '"monotone_constraints": [0, 0, 1, 0, 0, 0]', '"extra_seed": 6'),
    ("прибрали межу відстані", APP, '.info.get("distance_max", 30)', '.info.get("no_such_key", 30)'),
    ("у відмові повторюємо запит", APP, '"type": e["type"]}', '"type": e["type"], "input": e["input"]}'),
    ("будь-які символи в client_id", APP, 'Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")', "Field(min_length=1, max_length=64)"),
]
LEVELS = ["1. код", "2. тести", "3. модель", "4. запити"]


def levels(copy: Path) -> list[bool]:
    """Для кожного рівня: чи помітив він помилку."""
    env = {**os.environ, "PYTHONPATH": str(copy / "src"), "PYTHONWARNINGS": "ignore"}
    subprocess.run([sys.executable, "scripts/build_model.py"], cwd=copy, env=env, capture_output=True, check=True)
    out = subprocess.run([sys.executable, "scripts/pyramid.py", "--all"], cwd=copy, env=env, capture_output=True, text=True, check=False).stdout
    marks = [line.startswith("НІ") for line in out.splitlines() if line[:3] in ("ТАК", "НІ ")]
    if len(marks) != 4:
        raise RuntimeError(out)
    return marks


def main() -> None:
    print(f"{'помилка':38}" + "".join(f"{x:>11}" for x in LEVELS))
    caught = [0] * 4
    for name, file, old, new in [("нічого не ламали", APP, "", ""), *BUGS]:
        with tempfile.TemporaryDirectory() as tmp:
            copy, t = Path(tmp) / "p", time.perf_counter()
            shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "models*", "artifacts", ".*cache", ".venv", "ml*"))
            text = (copy / file).read_text(encoding="utf-8")
            if old and text.count(old) != 1:
                raise RuntimeError(f"{name}: не знайшли місце")
            (copy / file).write_text(text.replace(old, new) if old else text, encoding="utf-8")
            marks = levels(copy)
        caught = [c + m for c, m in zip(caught, marks, strict=True)]
        print(f"{name:38}" + "".join(f"{'ЗЛОВИВ' if m else '·':>11}" for m in marks) + f"   {time.perf_counter() - t:.0f} с", flush=True)
    print(f"{'разом із ' + str(len(BUGS)):38}" + "".join(f"{c:>11}" for c in caught))


if __name__ == "__main__":
    main()
