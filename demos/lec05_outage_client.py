"""Лекція 5: сорок запитів на секунду впродовж 22 секунд. Посередині база замовкає."""
import asyncio
import csv
import sys
import time

import httpx

BODY = {"client_id": "rider_1", "station_id": 1, "distance_km": 3.2, "temp_c": 12, "start_at": "2026-03-30T08:15:00+03:00"}


async def one(c: httpx.AsyncClient, t0: float, rows: list) -> None:
    t = time.perf_counter()
    try:
        r = await c.post("/predict", json=BODY)
        rows.append((round(t - t0, 2), round((time.perf_counter() - t) * 1000), r.status_code))
    except httpx.HTTPError:
        rows.append((round(t - t0, 2), 3000, 0))


async def main(url: str, out: str, seconds: int = 22, rps: int = 40) -> None:
    rows: list = []
    async with httpx.AsyncClient(base_url=url, timeout=3, limits=httpx.Limits(max_connections=400)) as c:
        t0, tasks = time.perf_counter(), []
        for i in range(seconds * rps):
            await asyncio.sleep(max(0, t0 + i / rps - time.perf_counter()))
            tasks.append(asyncio.create_task(one(c, t0, rows)))
        await asyncio.gather(*tasks)
    with open(out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("t", "ms", "status"), *sorted(rows)])
    during = [r for r in rows if 6 <= r[0] <= 16]
    print(f"{out}: усього {len(rows)}, відповіли {sum(r[2] == 200 for r in rows)}; під час аварії {sum(r[2] == 200 for r in during)} з {len(during)}")


asyncio.run(main(sys.argv[1], sys.argv[2]))
