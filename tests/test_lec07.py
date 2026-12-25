"""Рівень 2: виправлення лекції 6."""
from sqlalchemy import create_engine, text

from bikepulse.serving.journal import Journal, meta


def test_one_bad_record_does_not_kill_the_batch(tmp_path):
    """Раніше одна зіпсована записка забирала з собою всю пачку."""
    engine = create_engine(f"sqlite:///{tmp_path}/j.db")
    meta.create_all(engine)
    j = Journal(engine)
    for i in range(20):
        j.put({"request_id": f"r{i}", "client_id": None if i == 7 else f"u{i}"})  # порожній client_id база не прийме
    j.thread.start()
    j.close()
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM prediction_log")).scalar() == 19
    assert j.dropped == 1
