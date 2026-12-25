"""Звіт про випуск: спершу перевіряємо сам експеримент, потім моделі (лекція 5, частина 2)."""
from __future__ import annotations

import math

from sqlalchemy import Engine, text

ALPHA = 0.001


def check_srm(champion: int, challenger: int, ratio: float) -> dict:
    """Чи відповідає поділ клієнтів задуманому. Критерій хі-квадрат, один ступінь свободи."""
    n = champion + challenger
    if not 0 < ratio < 1 or n * min(ratio, 1 - ratio) < 5:
        return {"checked": False, "reason": "поділу немає або замало клієнтів"}
    e_new, e_old = n * ratio, n * (1 - ratio)
    chi2 = (challenger - e_new) ** 2 / e_new + (champion - e_old) ** 2 / e_old
    p = math.erfc(math.sqrt(chi2 / 2))  # для одного ступеня свободи SciPy не потрібен
    return {"checked": True, "broken": p < ALPHA, "chi2": round(chi2, 3), "p_value": p,
            "share": round(challenger / n, 4), "expected": ratio}


SHADOW = text("""
SELECT count(*), count(shadow_eta_min), count(error), avg(abs(shadow_eta_min - eta_min)),
       max(abs(shadow_eta_min - eta_min)) FROM prediction_log WHERE mode = 'shadow'""")
CLIENTS = text("SELECT assigned, count(DISTINCT client_id), count(*), count(error) FROM prediction_log "
               "WHERE mode = 'canary' GROUP BY assigned")
QUALITY = text("""
SELECT assigned, count(*), avg(e), sum((e - m) * (e - m)) / (count(*) - 1) FROM (
  SELECT p.assigned, abs(r.actual_min - p.eta_min) AS e, avg(abs(r.actual_min - p.eta_min)) OVER (PARTITION BY p.assigned) AS m
  FROM prediction_log p JOIN ride_result r USING (request_id) WHERE p.mode = 'canary') t
GROUP BY assigned HAVING count(*) > 1""")


def build(engine: Engine, mode: str, ratio: float) -> dict:
    with engine.connect() as conn:
        if mode == "shadow":
            n, ok, bad, mean, top = conn.execute(SHADOW).one()
            return {"mode": mode, "requests": n, "compared": ok, "challenger_errors": bad,
                    "mean_difference_min": mean, "max_difference_min": top}
        groups = {a: {"clients": c, "requests": n, "errors": e} for a, c, n, e in conn.execute(CLIENTS)}
        quality = {a: (n, float(m), float(v)) for a, n, m, v in conn.execute(QUALITY)}
    count = {g: groups.get(g, {}).get("clients", 0) for g in ("champion", "challenger")}
    out: dict = {"mode": mode, "groups": groups, "srm": check_srm(count["champion"], count["challenger"], ratio)}
    if out["srm"].get("broken"):
        out["quality"] = "не показуємо: спершу знайдіть, куди зникли клієнти"
    elif len(quality) == 2:
        (n1, m1, v1), (n2, m2, v2) = quality["champion"], quality["challenger"]
        half = 1.96 * math.sqrt(v1 / n1 + v2 / n2)
        out["quality"] = {"mae_champion": round(m1, 3), "mae_challenger": round(m2, 3), "gain_min": round(m1 - m2, 3),
                          "gain_95": [round(m1 - m2 - half, 3), round(m1 - m2 + half, 3)], "rides": [n1, n2]}
    return out
