"""Рівень 4. Що зробить сервіс із запитом, якого ніхто не чекав? (лекція 6)"""
import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

TRIP = {"client_id": "rider_1", "station_id": 9, "distance_km": 2.0, "temp_c": 18, "start_at": "2026-03-30T14:15:00+03:00"}

ATTACKS = {
    "NaN": {"distance_km": float("nan")},
    "нескінченність": {"distance_km": float("inf")},
    "мінус нескінченність": {"temp_c": float("-inf")},
    "від'ємна відстань": {"distance_km": -5},
    "далі, ніж знає модель": {"distance_km": 25},
    "true замість числа": {"distance_km": True},
    "SQL": {"client_id": "u1' OR '1'='1; DROP TABLE trips;--"},
    "HTML": {"client_id": "<script>alert(1)</script>"},
    "нульовий символ": {"client_id": "a\x00b"},
    "зламаний Unicode": {"client_id": "\ud800"},
    "10 000 літер": {"client_id": "A" * 10_000},
    "рік 1": {"start_at": "0001-01-01T00:00:00+14:00"},
    "рік 9999": {"start_at": "9999-12-31T23:59:00-12:00"},
    "зайве поле": {"is_admin": True},
}


def send(api, body: str):
    return api.post("/predict", content=body.encode(), headers={"Content-Type": "application/json"})


@pytest.mark.parametrize("name", ATTACKS)
def test_attack_is_refused(api, name):
    r = send(api, json.dumps({**TRIP, **ATTACKS[name]}))  # json.dumps пише NaN та Infinity, як це роблять справжні клієнти
    assert r.status_code == 422, f"{name}: {r.status_code}"


# Hypothesis сам вигадує запити: правильні поля з дивними значеннями
anything = st.none() | st.booleans() | st.integers() | st.floats() | st.text() | st.datetimes().map(str) | st.lists(st.integers(), max_size=3)
odd_trip = st.fixed_dictionaries({}, optional={k: anything | st.just(v) for k, v in TRIP.items()})


@settings(max_examples=400, deadline=None)
@given(odd_trip)
def test_never_500(api, trip):
    r = send(api, json.dumps({**TRIP, **trip}))
    assert r.status_code in (200, 422), (r.status_code, trip)


def test_refusal_does_not_echo_input(api):
    """У відмові не повторюємо чужий текст: він потрапить у чийсь журнал або браузер."""
    assert "<script>" not in send(api, json.dumps({**TRIP, "client_id": "<script>alert(1)</script>"})).text
