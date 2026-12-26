"""Чи ваші оновлені ворота зупиняють модель з вашої аварії (номер із practice/passport.json)."""

import json
import sys
from pathlib import Path

import pytest

from cloudpulse.evaluation.release_gate import check_release

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from candidate import load  # noqa: E402

PASSPORT = HERE.parent / "passport.json"


@pytest.mark.skipif(not PASSPORT.exists(), reason="спершу створіть паспорт")
def test_incident_model_is_stopped() -> None:
    number = json.loads(PASSPORT.read_text(encoding="utf-8"))["incident"]["lab-07"]
    assert check_release(load(f"incident_{number}")), "модель з аварії знову пройшла"
    assert check_release(load("good_1")) == [] and check_release(load("good_2")) == []
