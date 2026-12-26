"""Відкриті тести великої задачі ЛР 4. Запуск: uv run pytest practice/lab-04/test_big_task.py"""

from pathlib import Path

import numpy as np
import pytest

from cloudpulse.pipelines.release_decision import (
    Candidate,
    ReleasePolicy,
    current_champion,
    decide_release,
    rollback,
)

RNG = np.random.default_rng(3)
N = 6000
Y = RNG.uniform(5, 60, N)
NOISE = RNG.normal(0, 1, N)
CHAMPION = Y + 6 * NOISE
AIRPORT = RNG.random(N) < 0.1
SEGMENTS = {"airport": AIRPORT, "tiny": np.arange(N) < 5}


def cand(name: str, k: float = 5.0, p95: float = 5.0, airport_k: float | None = None) -> Candidate:
    scale = np.where(AIRPORT, airport_k if airport_k is not None else k, k)
    return Candidate(name, Y + scale * NOISE, p95)


def run(tmp: Path, *cands: Candidate, run_id: str = "r1", **policy: float):
    return decide_release(run_id, Y, CHAMPION, list(cands), SEGMENTS, tmp / "j.jsonl", ReleasePolicy(**policy))


def test_best_of_good_candidates_wins(tmp_path: Path) -> None:
    d = run(tmp_path, cand("good", 5.0), cand("best", 4.5), cand("worse", 6.5))
    assert d.winner == "best"
    assert d.reasons["worse"] and not d.reasons["good"]


def test_segment_damage_blocks_release(tmp_path: Path) -> None:
    d = run(tmp_path, cand("sly", 5.0, airport_k=6.6))
    assert d.winner is None
    assert any("airport" in r for r in d.reasons["sly"])


def test_tiny_segment_is_ignored(tmp_path: Path) -> None:
    pred = cand("x").pred.copy()
    pred[:5] += 40
    assert run(tmp_path, Candidate("x", pred, 5.0)).winner == "x"


def test_almost_equal_models_choose_faster(tmp_path: Path) -> None:
    assert run(tmp_path, cand("slow", 5.0, p95=9.0), cand("fast", 5.01, p95=2.0)).winner == "fast"


def test_slow_model_is_rejected(tmp_path: Path) -> None:
    assert run(tmp_path, cand("slow", 4.0, p95=25.0)).winner is None


def test_many_attempts_need_stronger_evidence(tmp_path: Path) -> None:
    """Покращення з p близько 0,02: для одного кандидата досить, для найкращого з п'яти ні."""
    gain = np.clip(RNG.normal(0, 1, N), -5, 5)
    gain = (gain - gain.mean()) / gain.std() + 2.05 / np.sqrt(N)
    square = 36 * NOISE**2 + 10
    base = Y + np.sqrt(square)
    luck = Candidate("lucky", Y + np.sqrt(square - gain), 5.0)
    bad = [Candidate(f"bad{i}", base + 3, 5.0) for i in range(4)]
    policy = ReleasePolicy(min_improvement_pct=0.0)
    seg: dict[str, np.ndarray] = {}
    assert decide_release("one", Y, base, [luck], seg, tmp_path / "a.jsonl", policy).winner == "lucky"
    assert decide_release("five", Y, base, [luck, *bad], seg, tmp_path / "b.jsonl", policy).winner is None


def test_repeated_run_does_not_add_records(tmp_path: Path) -> None:
    first = run(tmp_path, cand("a"))
    size = (tmp_path / "j.jsonl").stat().st_size
    assert run(tmp_path, cand("b", 4.0)) == first, "той самий run_id повертає те саме рішення"
    assert (tmp_path / "j.jsonl").stat().st_size == size


def test_rollback_goes_back_step_by_step(tmp_path: Path) -> None:
    j = tmp_path / "j.jsonl"
    assert current_champion(j) == "initial"
    run(tmp_path, cand("a"), run_id="r1")
    run(tmp_path, cand("b"), run_id="r2")
    run(tmp_path, cand("bad", 9.0), run_id="r3")
    assert current_champion(j) == "b", "відхилений кандидат не змінює поточну модель"
    assert rollback(j, "скарги") == "a"
    assert rollback(j, "ще скарги") == "initial"
    with pytest.raises(ValueError):
        rollback(j, "нікуди")
