"""Command-line interface for CloudPulse ML Platform (v0.1 — Full Engineering Suite)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import joblib
import polars as pl
import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

from cloudpulse import __version__
from cloudpulse.config import load_config
from cloudpulse.data.loader import download_month_parquet, load_and_clean_trips
from cloudpulse.data.profiler import profile_parquet, save_profile_json
from cloudpulse.evaluation.defect_audit import run_defect_audit
from cloudpulse.evaluation.perf import StageResourceUsage, measure_stage
from cloudpulse.evaluation.report import generate_v01_report
from cloudpulse.evaluation.time_cv import run_expanding_cv_benchmark
from cloudpulse.features.basic import build_basic_features
from cloudpulse.logging_utils import configure_logging
from cloudpulse.models.baseline import (
    compute_metrics,
    compute_slice_metrics,
    save_artifacts,
    train_and_evaluate,
)

app = typer.Typer(
    name="cloudpulse",
    help="CloudPulse ML Platform CLI — Cloud-Native ML Engineering & MLOps.",
    no_args_is_help=True,
)
console = Console()

ConfigOption = Annotated[
    Path,
    typer.Option("--config", "-c", help="Path to YAML configuration file"),
]


@app.command()
def info() -> None:
    """Display CloudPulse package version and release info."""
    console.print(f"[bold cyan]CloudPulse ML Platform[/bold cyan] v{__version__}")


@app.command()
def profile(
    config: ConfigOption = Path("configs/base.yaml"),
    figures_dir: Annotated[Path, typer.Option("--figures-dir")] = Path("reports/figures"),
) -> None:
    """Profile full monthly NYC TLC Parquet dataset (anomalies, speed, zones, 4-panel plot)."""
    configure_logging()
    cfg = load_config(config)
    train_path = download_month_parquet(cfg.data.train_month, cfg.data.raw_dir)
    rep = profile_parquet(train_path, figures_dir=figures_dir)
    save_profile_json(rep, cfg.data.artifacts_dir / "data_profile.json")

    table = Table(title=f"Full-Month Data Profile ({rep.month_file})")
    table.add_column("Diagnostic", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Total Rows", f"{rep.total_rows:,}")
    table.add_row("Valid Rows", f"{rep.valid_rows:,} ({rep.valid_ratio_pct:.2f}%)")
    table.add_row("Duration <= 0", f"{rep.non_positive_duration_rows:,}")
    table.add_row("Duration > 120 min", f"{rep.extreme_duration_gt_120_rows:,}")
    table.add_row("Distance <= 0", f"{rep.non_positive_distance_rows:,}")
    table.add_row("Impossible Speed > 100 mph", f"{rep.impossible_speed_gt_100mph_rows:,}")
    table.add_row("Airport Share (JFK/LGA)", f"{rep.airport_trip_share_pct:.2f}%")
    table.add_row("Median / P95 ETA (min)", f"{rep.median_duration_min} / {rep.p95_duration_min}")
    console.print(table)


@app.command(name="audit-defects")
def audit_defects(
    config: ConfigOption = Path("configs/base.yaml"),
    figures_dir: Annotated[Path, typer.Option("--figures-dir")] = Path("reports/figures"),
) -> None:
    """Empirically quantify how 5 notebook defects distort RMSE vs honest OOT baseline."""
    configure_logging()
    cfg = load_config(config)
    train_path = download_month_parquet(cfg.data.train_month, cfg.data.raw_dir)
    val_path = download_month_parquet(cfg.data.val_month, cfg.data.raw_dir)

    raw_sample = pl.read_parquet(train_path).sample(
        n=cfg.data.sample_size or 100_000, seed=cfg.seed
    )
    df_tr = load_and_clean_trips(train_path, cfg.data, seed=cfg.seed, include_total_amount=True)
    df_va = load_and_clean_trips(val_path, cfg.data, seed=cfg.seed, include_total_amount=True)

    results = run_defect_audit(raw_sample, df_va, df_tr, seed=cfg.seed, figures_dir=figures_dir)
    table = Table(title="Empirical Defect Audit (5 Scenarios)")
    table.add_column("Scenario", style="cyan")
    table.add_column("RMSE", style="yellow")
    table.add_column("Delta vs OOT", style="magenta")
    table.add_column("Verdict", style="green")
    for r in results:
        sign = "+" if r.delta_vs_clean_rmse > 0 else ""
        table.add_row(
            r.description, f"{r.rmse:.4f}", f"{sign}{r.delta_vs_clean_rmse:.4f}", r.verdict
        )
    console.print(table)


@app.command()
def benchmark(
    config: ConfigOption = Path("configs/base.yaml"),
    report_path: Annotated[Path, typer.Option("--report")] = Path(
        "reports/v0.1_engineering_report.md"
    ),
    sla_ms: Annotated[float, typer.Option("--sla-ms")] = 15.0,
) -> None:
    """Run full v0.1 research suite: profile, defect audit, 4-model CV + latency, and MD report."""
    configure_logging()
    cfg = load_config(config)
    figures_dir = report_path.parent / "figures"
    stages: list[StageResourceUsage] = []

    train_path = download_month_parquet(cfg.data.train_month, cfg.data.raw_dir)
    val_path = download_month_parquet(cfg.data.val_month, cfg.data.raw_dir)

    prof, s1 = measure_stage(
        "full_month_profile", lambda: profile_parquet(train_path, figures_dir=figures_dir)
    )
    stages.append(s1)

    df_tr, s2 = measure_stage(
        "load_clean_train",
        lambda: load_and_clean_trips(
            train_path, cfg.data, seed=cfg.seed, include_total_amount=True
        ),
    )
    stages.append(s2)

    df_va, s3 = measure_stage(
        "load_clean_val",
        lambda: load_and_clean_trips(val_path, cfg.data, seed=cfg.seed, include_total_amount=True),
    )
    stages.append(s3)

    raw_sample = pl.read_parquet(train_path).sample(
        n=cfg.data.sample_size or 100_000, seed=cfg.seed
    )
    defects, s4 = measure_stage(
        "defect_audit_5_scenarios",
        lambda: run_defect_audit(raw_sample, df_va, df_tr, seed=cfg.seed, figures_dir=figures_dir),
    )
    stages.append(s4)

    bench, s5 = measure_stage(
        "4_model_expanding_cv_latency",
        lambda: run_expanding_cv_benchmark(
            df_tr, df_va, seed=cfg.seed, sla_ms=sla_ms, figures_dir=figures_dir
        ),
    )
    stages.append(s5)

    out_md = generate_v01_report(prof, defects, bench, stages, report_path, sla_ms=sla_ms)
    console.print(f"[bold green]Generated full v0.1 report:[/bold green] {out_md}")


@app.command()
def train(
    config: ConfigOption = Path("configs/base.yaml"),
    json_logs: Annotated[
        bool,
        typer.Option("--json-logs", help="Emit JSON structured logs"),
    ] = False,
) -> None:
    """Download monthly NYC TLC Parquet, train deterministic baseline, and evaluate slices."""
    configure_logging(serialize=json_logs)
    cfg = load_config(config)
    logger.info("Starting CloudPulse v{} training with config={}", __version__, config)

    train_path = download_month_parquet(cfg.data.train_month, cfg.data.raw_dir)
    val_path = download_month_parquet(cfg.data.val_month, cfg.data.raw_dir)

    df_train = load_and_clean_trips(train_path, cfg.data, seed=cfg.seed)
    df_val = load_and_clean_trips(val_path, cfg.data, seed=cfg.seed)

    x_train, y_train, feature_names = build_basic_features(df_train)
    x_val, y_val, _ = build_basic_features(df_val)

    model, metrics, y_pred = train_and_evaluate(x_train, y_train, x_val, y_val, cfg)
    slices = compute_slice_metrics(df_val, y_val, y_pred)
    save_artifacts(
        model,
        metrics,
        feature_names,
        cfg.data.artifacts_dir,
        model_tag=cfg.model.type,
        slice_metrics=slices,
    )

    table = Table(title=f"CloudPulse Baseline ({cfg.model.type})")
    table.add_column("Metric / Slice", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Train Month / Rows", f"{cfg.data.train_month} ({metrics.n_train:,})")
    table.add_row("Val Month / Rows", f"{cfg.data.val_month} ({metrics.n_val:,})")
    table.add_row("Val RMSE (min)", f"{metrics.rmse:.4f}")
    table.add_row("Val MAE (min)", f"{metrics.mae:.4f}")
    table.add_row("Val MAPE (%)", f"{metrics.mape_pct:.2f}%")
    table.add_row("P95 Abs Error (min)", f"{metrics.p95_abs_error:.2f}")
    table.add_row("Train Time (s)", f"{metrics.train_seconds:.2f}")
    for slice_name, s_vals in slices.items():
        table.add_row(
            f"Slice: {slice_name}",
            f"RMSE={s_vals['rmse']:.3f} | MAE={s_vals['mae']:.3f} (n={int(s_vals['count']):,})",
        )
    console.print(table)


@app.command()
def evaluate(
    config: ConfigOption = Path("configs/base.yaml"),
) -> None:
    """Evaluate persisted baseline model on the configured validation month."""
    configure_logging()
    cfg = load_config(config)
    model_path = cfg.data.artifacts_dir / f"{cfg.model.type}_model.joblib"
    if not model_path.exists():
        msg = f"Model artifact not found: {model_path}. Run `cloudpulse train` first."
        raise typer.BadParameter(msg)

    bundle = joblib.load(model_path)
    val_path = download_month_parquet(cfg.data.val_month, cfg.data.raw_dir)
    df_val = load_and_clean_trips(val_path, cfg.data, seed=cfg.seed)
    x_val, y_val, _ = build_basic_features(df_val)

    y_pred = bundle["model"].predict(x_val)
    metrics = compute_metrics(y_true=y_val, y_pred=y_pred, train_seconds=0.0, n_train=0)
    payload = {"val_month": cfg.data.val_month, "rmse": metrics.rmse, "mae": metrics.mae}
    console.print_json(json.dumps(payload))
