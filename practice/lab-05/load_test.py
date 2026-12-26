"""Навантаження на сервіс: 20 одночасних клієнтів по 10 запитів, у кожному 6 поїздок.

uv run python practice/lab-05/load_test.py 3        # аварія № 3 з паспорта
uv run python practice/lab-05/load_test.py fixed    # ваш fixed_service.py
"""

import importlib.util
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import uvicorn

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def load_app(name: str):
    path = HERE / (f"slow_service_{name}.py" if name.isdigit() else f"{name}_service.py")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module.app


def measure(name: str, clients: int = 20, per_client: int = 10) -> dict:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(load_app(name), port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)

    def client(c: int) -> list[tuple[float, bool]]:
        out = []
        rng = np.random.default_rng(c)
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60) as http:
            for i in range(per_client):
                zones = [int(z) for z in rng.choice([132, 138, 161, 162, 186, 230, 236, 237], 6)]
                dist = [round(float(d), 1) for d in rng.uniform(1, 15, 6)]
                want = [round(3.1 * d + 0.8 * (5.0 + z % 17), 3) for d, z in zip(dist, zones, strict=True)]
                t0 = time.perf_counter()
                r = http.post("/predict", json={"request_id": f"{c}-{i}", "zones": zones, "distances": dist})
                ms = (time.perf_counter() - t0) * 1000
                out.append((ms, r.status_code == 200 and np.allclose(r.json()["eta"], want, atol=0.01)))
        return out

    t0 = time.perf_counter()
    with ThreadPoolExecutor(clients) as pool:
        rows = [x for part in pool.map(client, range(clients)) for x in part]
    total = time.perf_counter() - t0
    server.should_exit = True
    thread.join(timeout=20)
    import parts

    ms = [x[0] for x in rows]
    return {
        "rps": round(len(rows) / total, 1),
        "p50_ms": round(float(np.percentile(ms, 50)), 1),
        "p95_ms": round(float(np.percentile(ms, 95)), 1),
        "correct": all(x[1] for x in rows),
        "logged": len(set(parts.LOG)),
        "requests": len(rows),
        **parts.COUNT,
    }


if __name__ == "__main__":
    print(measure(sys.argv[1] if len(sys.argv) > 1 else "fixed"))
