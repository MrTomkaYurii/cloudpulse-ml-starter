"""Рахунок за місяць для різних міст. python demos/lec10_finops.py"""
from bikepulse.finops import breakeven, error_budget_minutes, replicas, run_cost

SERVER = 12.23
print(f"{'запитів на місяць':>18}{'засинає':>10}{'1 тепла копія':>15}{'сервер':>9}")
for n in (100_000, 1_000_000, 3_000_000, 5_000_000, 10_000_000, 30_000_000):
    a, b = run_cost(n, 10), run_cost(n, 10, warm=1)
    print(f"{n:18,}{a:10.2f}{b:15.2f}{SERVER:9.2f}".replace(",", " "))
print(f"\nсервер вигідніший від {breakeven(SERVER, ms=10) / 1e6:.1f} млн запитів на місяць")
print(f"без безкоштовної частки: від {breakeven(SERVER, ms=10, free=False) / 1e6:.1f} млн")
print(f"якщо копія обслуговує 4 запити разом: від {breakeven(SERVER, ms=10, together=4) / 1e6:.1f} млн")
print(f"мільйон запитів по 10 мс: {run_cost(1e6, 10, free=False):.2f} USD, по 110 мс: {run_cost(1e6, 110, free=False):.2f} USD")
print(f"\nкопій для 500 запитів/с, якщо одна витримує 451: {replicas(500, 451)}")
for slo in (0.99, 0.995, 0.999, 0.9999):
    print(f"SLO {slo:.2%}: можна не працювати {error_budget_minutes(slo):6.1f} хв за 30 днів")
