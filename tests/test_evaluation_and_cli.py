"""Comprehensive tests for profiler, defect audit, Expanding CV, latency, report, and CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from cloudpulse.cli import app
from cloudpulse.config import AppConfig, DataConfig, load_config
from cloudpulse.data.loader import generate_synthetic_trips, load_and_clean_trips
from cloudpulse.data.profiler import profile_parquet, save_profile_json
from cloudpulse.evaluation.defect_audit import run_defect_audit
from cloudpulse.evaluation.perf import measure_stage
from cloudpulse.evaluation.report import generate_v01_report
from cloudpulse.evaluation.time_cv import bootstrap_rmse_ci, run_expanding_cv_benchmark

runner = CliRunner()


def _prepare_synthetic_months(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    p1 = raw_dir / "yellow_tripdata_2024-01.parquet"
    p2 = raw_dir / "yellow_tripdata_2024-02.parquet"
    generate_synthetic_trips(n_rows=1_200, seed=42, month="2024-01").write_parquet(p1)
    generate_synthetic_trips(n_rows=800, seed=43, month="2024-02").write_parquet(p2)

    cfg_path = tmp_path / "test_cfg.yaml"
    cfg_dict = {
        "project_name": "cloudpulse",
        "seed": 42,
        "data": {
            "train_month": "2024-01",
            "val_month": "2024-02",
            "sample_size": 1_200,
            "raw_dir": str(raw_dir),
            "artifacts_dir": str(tmp_path / "artifacts"),
        },
        "model": {"type": "ridge", "params": {"alpha": 1.0}},
    }
    cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")
    return p1, p2, cfg_path


def test_env_var_overrides_seed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CLOUDPULSE_SEED", "99")
    cfg = AppConfig(data=DataConfig(train_month="2024-01", val_month="2024-02", raw_dir=tmp_path))
    assert cfg.seed == 99


def test_profiler_and_plot_generation(tmp_path: Path) -> None:
    p1, _, _ = _prepare_synthetic_months(tmp_path)
    figs = tmp_path / "figures"
    rep = profile_parquet(p1, figures_dir=figs)
    out_json = save_profile_json(rep, tmp_path / "profile.json")

    assert rep.total_rows == 1_200
    assert rep.valid_rows > 1_000
    assert (figs / "v01_data_profile.png").exists()
    assert out_json.exists()


def test_bootstrap_ci_bounds() -> None:
    y_true = np.linspace(5.0, 25.0, 500, dtype=np.float32)
    y_pred = y_true + np.random.default_rng(0).normal(0.0, 2.0, size=500).astype(np.float32)
    low, high = bootstrap_rmse_ci(y_true, y_pred, n_resamples=100, seed=42)
    assert 1.5 < low < high < 2.5


def test_defect_audit_and_expanding_cv_and_report(tmp_path: Path) -> None:
    p1, p2, cfg_path = _prepare_synthetic_months(tmp_path)
    cfg = load_config(cfg_path)
    figs = tmp_path / "reports" / "figures"

    prof, s1 = measure_stage("profile", lambda: profile_parquet(p1, figures_dir=figs))
    df_raw = generate_synthetic_trips(n_rows=1_200, seed=42, month="2024-01")
    df_tr = load_and_clean_trips(p1, cfg.data, seed=42, include_total_amount=True)
    df_va = load_and_clean_trips(p2, cfg.data, seed=42, include_total_amount=True)

    defects = run_defect_audit(df_raw, df_va, df_tr, seed=42, figures_dir=figs)
    assert len(defects) == 5
    # Target leakage MUST artificially lower RMSE vs honest OOT!
    leak_res = next(d for d in defects if d.scenario_id == "1_target_leakage")
    assert leak_res.delta_vs_clean_rmse < 0.0
    assert (figs / "v01_defect_audit.png").exists()

    benchmarks = run_expanding_cv_benchmark(
        df_tr, df_va, seed=42, n_cv_folds=2, n_bootstrap=50, sla_ms=50.0, figures_dir=figs
    )
    assert len(benchmarks) == 4
    assert (figs / "v01_model_benchmark.png").exists()
    assert (figs / "v01_accuracy_latency_tradeoff.png").exists()

    report_md = generate_v01_report(
        prof, defects, benchmarks, [s1], tmp_path / "reports" / "v0.1_report.md", sla_ms=50.0
    )
    content = report_md.read_text(encoding="utf-8")
    assert "Decision Matrix" in content
    assert "v01_data_profile.png" in content


def test_cli_commands_end_to_end(tmp_path: Path) -> None:
    _, _, cfg_path = _prepare_synthetic_months(tmp_path)
    r_info = runner.invoke(app, ["info"])
    assert r_info.exit_code == 0
    assert "CloudPulse" in r_info.stdout

    r_prof = runner.invoke(
        app, ["profile", "--config", str(cfg_path), "--figures-dir", str(tmp_path / "figs")]
    )
    assert r_prof.exit_code == 0

    r_train = runner.invoke(app, ["train", "--config", str(cfg_path)])
    assert r_train.exit_code == 0

    r_eval = runner.invoke(app, ["evaluate", "--config", str(cfg_path)])
    assert r_eval.exit_code == 0
    assert "rmse" in r_eval.stdout
