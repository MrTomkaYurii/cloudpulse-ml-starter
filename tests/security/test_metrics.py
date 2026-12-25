"""Сторінка /metrics: лічильники є, особистого немає."""


def test_metrics_page(api):
    api.post("/predict", json={"client_id": "t", "station_id": 9, "distance_km": 2.0, "temp_c": 18, "start_at": "2026-03-30T14:15:00+03:00"})
    page = api.get("/metrics").text
    assert 'bikepulse_requests_total{code="200",endpoint="/predict"}' in page
    assert "client_id" not in page
