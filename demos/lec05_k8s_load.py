"""Навантажує сервіс у кластері й рахує помилки: python load.py <секунди> <потоки>"""
import json, sys, threading, time, urllib.request
S, N = int(sys.argv[1]), int(sys.argv[2])
BODY = json.dumps(dict(client_id="a", station_id=5, distance_km=3.2, temp_c=18, start_at="2026-12-26T08:00:00+02:00")).encode()
ok = bad = 0
def go():
    global ok, bad
    while time.time() < END:
        try:
            r = urllib.request.Request("http://127.0.0.1:30080/predict", BODY, {"content-type": "application/json"})
            urllib.request.urlopen(r, timeout=5).read(); ok += 1
        except Exception: bad += 1
END = time.time() + S; T = [threading.Thread(target=go) for _ in range(N)]
[t.start() for t in T]; [t.join() for t in T]
print(f"відповідей {ok}, помилок {bad}, {ok / S:.0f} за секунду")
