"""Звіт Evidently: спека проти березня. Окреме середовище: пакет поки не працює з pandas 3.

~/evi/bin/python demos/lec08_evidently.py ref.csv cur.csv artifacts/evidently.html
"""
import sys

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ref, cur = (pd.read_csv(p) for p in sys.argv[1:3])
result = Report([DataDriftPreset(method="psi", threshold=0.25)]).run(cur, ref)
result.save_html(sys.argv[3])
for m in result.dict()["metrics"]:
    print(m["metric_name"] if "metric_name" in m else m.get("metric_id"), m["value"])
