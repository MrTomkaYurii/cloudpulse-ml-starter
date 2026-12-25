"""Лекція 5: один async def із важкою роботою зупиняє весь сервер. Міряємо сусідній /health."""
import asyncio
import statistics
import subprocess
import sys
import time

import httpx

APP = '''
import time
from fastapi import FastAPI
app = FastAPI()
@app.get("/health")
async def health(): return "ok"
@app.get("/blocking")
async def blocking(): time.sleep(0.05); return 1
@app.get("/threaded")
def threaded(): time.sleep(0.05); return 1
'''


async def measure(path: str, port: int) -> None:
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=30) as c:
        for _ in range(50):
            try:
                await c.get("/health")
                break
            except httpx.ConnectError:
                await asyncio.sleep(0.2)
        t0 = time.perf_counter()
        work = [asyncio.create_task(c.get(path)) for _ in range(40)]
        await asyncio.sleep(0.02)
        ms = []
        while not all(w.done() for w in work):
            t = time.perf_counter()
            await c.get("/health")
            ms.append((time.perf_counter() - t) * 1000)
        took = time.perf_counter() - t0
        print(f"{path:10} 40 запитів по 50 мс: {took:.2f} с, /health чекав найдовше {max(ms):.0f} мс, медіана {statistics.median(ms):.0f} мс")


if __name__ == "__main__":
    open("/tmp/loop_app.py", "w").write(APP)
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "loop_app:app", "--app-dir", "/tmp", "--port", "8190", "--log-level", "critical"])
    try:
        for p in ("/blocking", "/threaded"):
            asyncio.run(measure(p, 8190))
    finally:
        server.terminate()
