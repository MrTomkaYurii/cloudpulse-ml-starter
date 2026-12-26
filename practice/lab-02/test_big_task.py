"""Відкриті тести великої задачі ЛР 2. Запуск: uv run pytest practice/lab-02/test_big_task.py"""

from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest

from cloudpulse.data.ingest import ingest_batch, read_store
from cloudpulse.data.loader import generate_synthetic_trips


@pytest.fixture()
def batch() -> pl.DataFrame:
    return generate_synthetic_trips(500, seed=5, month="2024-01")


def balance(r) -> int:
    return r.accepted + r.duplicates + sum(r.quarantined.values())


def test_first_batch_is_loaded(batch: pl.DataFrame, tmp_path: Path) -> None:
    r = ingest_batch(batch, tmp_path, "b1", month="2024-01")
    assert (r.status, r.accepted, r.total) == ("loaded", 500, 500)
    assert read_store(tmp_path).height == 500


def test_same_batch_twice_changes_nothing(batch: pl.DataFrame, tmp_path: Path) -> None:
    ingest_batch(batch, tmp_path, "b1", month="2024-01")
    before = read_store(tmp_path)
    r = ingest_batch(batch, tmp_path, "b1", month="2024-01")
    assert r.status == "skipped"
    assert read_store(tmp_path).equals(before)


def test_duplicates_inside_and_between_batches(batch: pl.DataFrame, tmp_path: Path) -> None:
    ingest_batch(batch[:300], tmp_path, "b1", month="2024-01")
    second = pl.concat([batch[200:], batch[400:420]])
    r = ingest_batch(second, tmp_path, "b2", month="2024-01")
    assert (r.accepted, r.duplicates) == (200, 120)
    assert balance(r) == r.total
    assert read_store(tmp_path).height == 500


def test_foreign_month_goes_to_quarantine(batch: pl.DataFrame, tmp_path: Path) -> None:
    shift = [pl.col(c) + timedelta(days=365) for c in ("tpep_pickup_datetime", "tpep_dropoff_datetime")]
    mixed = pl.concat([batch[:480], batch[480:].with_columns(shift)])
    r = ingest_batch(mixed, tmp_path, "b1", month="2024-01")
    assert r.quarantined == {"outside_month": 20}
    assert balance(r) == r.total
    assert (tmp_path / "quarantine" / "b1.parquet").exists()


def test_bad_batch_leaves_store_untouched_and_can_be_resent(batch: pl.DataFrame, tmp_path: Path) -> None:
    ingest_batch(batch[:200], tmp_path, "b1", month="2024-01")
    before = read_store(tmp_path)
    rest = batch[200:]
    broken = rest.with_columns(
        pl.when(pl.int_range(pl.len()) < 60).then(-1.0).otherwise(pl.col("trip_distance")).alias("trip_distance")
    )
    r = ingest_batch(broken, tmp_path, "b2", month="2024-01", max_reject_ratio=0.10)
    assert r.status == "rejected" and r.quarantined == {"broken_row": 60}
    assert read_store(tmp_path).equals(before)
    assert ingest_batch(rest, tmp_path, "b2", month="2024-01").status == "loaded", "виправлену порцію треба прийняти"
    assert read_store(tmp_path).height == 500
