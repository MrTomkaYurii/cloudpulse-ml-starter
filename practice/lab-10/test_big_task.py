"""Відкриті тести великої задачі ЛР 10. Запуск: uv run pytest practice/lab-10/test_big_task.py

Ціни тут навчальні, щоб числа легко рахувалися на папері. Для свого розрахунку візьміть справжні.
"""

import pytest

from cloudpulse.finops.cost_model import (
    Load,
    Option,
    break_even_requests,
    choose_option,
    container_cost,
    replicas,
    serverless_cost,
)

FUNCTION = {"free_requests": 1_000_000, "per_million_requests": 0.20, "per_gb_second": 0.00002}
CONTAINER = {"per_vcpu_hour": 0.04, "per_gb_hour": 0.005}
LOAD = Load(requests=11_000_000, seconds=0.1, memory_gb=0.5, peak_rps=50)


def test_function_cost_by_hand() -> None:
    # запити: (11 млн − 1 млн) · 0,20 за млн = 2; обчислення: 11 млн · 0,1 с · 0,5 ГБ · 0,00002 = 11
    assert serverless_cost(LOAD, FUNCTION) == pytest.approx(13.0)


def test_free_requests_do_not_make_cost_negative() -> None:
    assert serverless_cost(Load(1000, 0.1, 0.5, 1), FUNCTION) == pytest.approx(0.001)


def test_replicas_have_spare_power_and_a_backup() -> None:
    assert replicas(peak_rps=50, rps_per_replica=20, spare=0.3) == 4  # 50 / 14 = 3,57
    assert replicas(peak_rps=70, rps_per_replica=20, spare=0.3) == 5  # рівно 5, а не 6
    assert replicas(peak_rps=1, rps_per_replica=20) == 2, "одна копія не переживе збою"
    with pytest.raises(ValueError):
        replicas(10, 0)


def test_container_cost_by_hand() -> None:
    # 2 копії · (0,5 · 0,04 + 1 · 0,005) · 730 год = 36,5
    assert container_cost(2, vcpu=0.5, memory_gb=1.0, prices=CONTAINER) == pytest.approx(36.5)


@pytest.mark.parametrize("fixed", [0.5, 36.5, 500.0])
def test_break_even_is_where_costs_are_equal(fixed: float) -> None:
    n = break_even_requests(LOAD, fixed, FUNCTION)
    same = Load(n, LOAD.seconds, LOAD.memory_gb, LOAD.peak_rps)
    assert serverless_cost(same, FUNCTION) == pytest.approx(fixed)


def test_cheapest_suitable_option_is_chosen() -> None:
    options = [Option("function", 13, 420), Option("container", 36.5, 80), Option("server", 90, 40)]
    best, why = choose_option(options, budget_usd=80, sla_ms=200)
    assert best is not None and best.name == "container"
    assert set(why) == {"function", "server"}


def test_no_suitable_option() -> None:
    best, why = choose_option([Option("server", 90, 40)], budget_usd=80, sla_ms=200)
    assert best is None and "server" in why
