"""Чотири рівні перевірок від найшвидшого. Перша невдача зупиняє все (лекція 6).

python scripts/pyramid.py          усі рівні
python scripts/pyramid.py --all    не зупинятися, показати всі невдачі
"""
from __future__ import annotations

import re
import subprocess
import sys
import time

PY = [sys.executable, "-m"]
TEST = [*PY, "pytest", "-q", "--no-header", "-p", "no:cacheprovider", "-W", "ignore"]
LEVELS: list[tuple[str, list[list[str]]]] = [
    ("1. Код без запуску", [[*PY, "ruff", "check", "src", "tests", "scripts"], [*PY, "mypy", "src/bikepulse/serving"]]),
    ("2. Код і дані", [[*TEST, "tests", "--ignore=tests/behavior", "--ignore=tests/security"]]),
    ("3. Поведінка моделі", [[*TEST, "tests/behavior"]]),
    ("4. Чужі запити", [[*TEST, "tests/security"]]),
]


def run(commands: list[list[str]]) -> tuple[bool, str, float]:
    t, note = time.perf_counter(), []
    for c in commands:
        p = subprocess.run(c, capture_output=True, text=True, encoding="utf-8", check=False)
        out = (p.stdout + p.stderr).strip()
        found = re.findall(r"\d+ (?:passed|failed|error)[^\n]*?(?= in |$)|no issues found in \d+ source files|Found \d+ errors?|All checks passed", out)
        note.append(found[-1] if found else out.splitlines()[-1] if out else "")
        if p.returncode:
            why = re.findall(r"^(?:FAILED|ERROR) (.*)$", out, re.MULTILINE) or [x for x in out.splitlines() if "error:" in x or re.search(r"[A-Z]+\d{3} ", x)]
            return False, "\n      ".join([note[-1], *why[:3]]), time.perf_counter() - t
    return True, ", ".join(note), time.perf_counter() - t


def main() -> int:
    bad = 0
    for name, commands in LEVELS:
        ok, note, sec = run(commands)
        print(f"{'ТАК' if ok else 'НІ ':3} {name:22}{sec:6.1f} с  {note}", flush=True)
        bad += not ok
        if not ok and "--all" not in sys.argv:
            print("Далі не йдемо: спершу полагодьте це.")
            break
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
