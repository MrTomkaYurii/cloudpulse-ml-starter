"""Command-line interface for CloudPulse ML Platform (v0.1 — Full Engineering Suite)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import polars as pl
import typer
from loguru import logger
from rich.console import Console
from rich.table import Table
from sklearn.metrics import root_mean_squared_error

from cloudpulse import __version__
from cloudpulse.config import load_config
from cloudpulse.data.cloud_query import benchmark_data_engines, query_cloud_parquet_summary
from cloudpulse.data.loader import download_month_parquet, load_and_clean_trips
from cloudpulse.data.profiler import profile_parquet, save_profile_json
from cloudpulse.data.validator import validate_and_quarantine
from cloudpulse.evaluation.conformal import evaluate_conformal, plot_conformal_diagnostics
from cloudpulse.evaluation.defect_audit import run_defect_audit
from cloudpulse.evaluation.perf import StageResourceUsage, measure_stage
from cloudpulse.evaluation.report import generate_v01_report
from cloudpulse.evaluation.report_v02 import generate_v02_report
from cloudpulse.evaluation.report_v03 import generate_v03_report
from cloudpulse.evaluation.report_v04 import generate_v04_report
from cloudpulse.evaluation.report_v05 import generate_v05_report
from cloudpulse.evaluation.report_v08 import generate_v08_report
from cloudpulse.evaluation.report_v09 import generate_v09_report
from cloudpulse.evaluation.time_cv import run_expanding_cv_benchmark
from cloudpulse.evaluation.time_split import build_temporal_splits
from cloudpulse.explainability.fairness_audit import run_fairness_audit
from cloudpulse.explainability.shap_explainer import (
    compute_global_shap_importance,
    explain_single_prediction,
)
from cloudpulse.features.basic import build_basic_features
from cloudpulse.features.pit_pipeline import (
    build_pit_dataframe,
    export_online_zone_features,
    run_pit_ablation_study,
)
from cloudpulse.llmops.drift_copilot import analyze_drift_incident, run_copilot_eval_suite
from cloudpulse.logging_utils import configure_logging
from cloudpulse.models.baseline import (
    compute_metrics,
    compute_slice_metrics,
    save_artifacts,
    train_and_evaluate,
)
from cloudpulse.models.hpo import run_multi_objective_hpo
from cloudpulse.models.onnx_export import benchmark_onnx_vs_native, export_lightgbm_to_onnx
from cloudpulse.models.registry import register_model_with_alias, resolve_tracking_uri
from cloudpulse.monitoring.drift import run_drift_analysis, save_drift_json
from cloudpulse.monitoring.retrain_trigger import evaluate_retrain_trigger
from cloudpulse.pipelines.ct_pipeline import run_continuous_training_dag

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

    raw_sample = pl.read_parquet(train_path).sample(n=cfg.data.sample_size or 100_000, seed=cfg.seed)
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
        table.add_row(r.description, f"{r.rmse:.4f}", f"{sign}{r.delta_vs_clean_rmse:.4f}", r.verdict)
    console.print(table)


@app.command()
def benchmark(
    config: ConfigOption = Path("configs/base.yaml"),
    report_path: Annotated[Path, typer.Option("--report")] = Path("reports/v0.1_engineering_report.md"),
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
        lambda: load_and_clean_trips(train_path, cfg.data, seed=cfg.seed, include_total_amount=True),
    )
    stages.append(s2)

    df_va, s3 = measure_stage(
        "load_clean_val",
        lambda: load_and_clean_trips(val_path, cfg.data, seed=cfg.seed, include_total_amount=True),
    )
    stages.append(s3)

    raw_sample = pl.read_parquet(train_path).sample(n=cfg.data.sample_size or 100_000, seed=cfg.seed)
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


@app.command(name="cloud-query")
def cloud_query(
    month: Annotated[str, typer.Option("--month", "-m")] = "2024-03",
) -> None:
    """Query remote NYC TLC Parquet directly over HTTPS via DuckDB httpfs (out-of-core)."""
    configure_logging()
    summary = query_cloud_parquet_summary(month=month)
    table = Table(title=f"DuckDB httpfs Cloud Query — NYC TLC {month} (Zero Full Download)")
    for col in summary.columns:
        table.add_column(col, style="cyan")
    for row in summary.head(12).to_dicts():
        table.add_row(*[str(row[c]) for c in summary.columns])
    console.print(table)


@app.command()
def validate(
    config: ConfigOption = Path("configs/base.yaml"),
    figures_dir: Annotated[Path, typer.Option("--figures-dir")] = Path("reports/figures"),
) -> None:
    """Validate raw monthly Parquet with Pandera Data Contract and quarantine bad rows."""
    configure_logging()
    cfg = load_config(config)
    train_path = download_month_parquet(cfg.data.train_month, cfg.data.raw_dir)
    raw_df = pl.read_parquet(train_path)
    valid_df, rep = validate_and_quarantine(
        raw_df,
        dataset_name=f"yellow_{cfg.data.train_month}",
        quarantine_dir=Path("data/quarantine"),
        figures_dir=figures_dir,
    )
    out_path = Path("data/processed/train_validated.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    valid_df.write_parquet(out_path)
    console.print(
        f"[green]Validated {rep.valid_rows:,}/{rep.total_rows:,} rows "
        f"(rejected={rep.reject_ratio:.2%}) -> {out_path}[/green]"
    )


@app.command(name="build-features")
def build_features(
    config: ConfigOption = Path("configs/base.yaml"),
) -> None:
    """Build strictly causal Point-in-Time features and materialize zone_online_features.parquet."""
    configure_logging()
    cfg = load_config(config)
    val_pq = Path("data/processed/train_validated.parquet")
    if not val_pq.exists():
        train_path = download_month_parquet(cfg.data.train_month, cfg.data.raw_dir)
        df_clean = load_and_clean_trips(train_path, cfg.data, seed=cfg.seed)
    else:
        df_clean = pl.read_parquet(val_pq)
        if cfg.data.sample_size is not None and df_clean.height > cfg.data.sample_size:
            df_clean = df_clean.sample(n=cfg.data.sample_size, seed=cfg.seed)

    pit_df = build_pit_dataframe(df_clean)
    pit_out = Path("data/processed/train_pit_features.parquet")
    pit_out.parent.mkdir(parents=True, exist_ok=True)
    pit_df.write_parquet(pit_out)
    online_out = export_online_zone_features(pit_df, Path("data/processed/zone_online_features.parquet"))
    console.print(f"[green]PIT features -> {pit_out} | Online snapshot -> {online_out}[/green]")


@app.command(name="data-benchmark")
def data_benchmark(
    config: ConfigOption = Path("configs/base.yaml"),
    report_path: Annotated[Path, typer.Option("--report")] = Path("reports/v0.2_data_engineering_report.md"),
) -> None:
    """Run full v0.2 suite: Pandas/Polars/DuckDB, httpfs, Pandera, PIT ablation & MD report."""
    configure_logging()
    cfg = load_config(config)
    figures_dir = report_path.parent / "figures"

    train_path = download_month_parquet(cfg.data.train_month, cfg.data.raw_dir)
    val_path = download_month_parquet(cfg.data.val_month, cfg.data.raw_dir)

    engines = benchmark_data_engines(train_path, figures_dir=figures_dir)
    cloud_summary = query_cloud_parquet_summary(month="2024-03")

    raw_train = pl.read_parquet(train_path)
    valid_train_full, val_rep = validate_and_quarantine(
        raw_train,
        dataset_name=f"yellow_{cfg.data.train_month}",
        quarantine_dir=Path("data/quarantine"),
        figures_dir=figures_dir,
    )
    df_tr = valid_train_full.sample(n=cfg.data.sample_size or 100_000, seed=cfg.seed)
    df_va = load_and_clean_trips(val_path, cfg.data, seed=cfg.seed)

    pit_tr = build_pit_dataframe(df_tr)
    export_online_zone_features(pit_tr, Path("data/processed/zone_online_features.parquet"))

    ablation = run_pit_ablation_study(df_tr, df_va, seed=cfg.seed, figures_dir=figures_dir)
    out_md = generate_v02_report(engines, val_rep, ablation, cloud_summary.height, report_path)
    console.print(f"[bold green]Generated full v0.2 report:[/bold green] {out_md}")


@app.command(name="hpo-register")
def hpo_register(
    config: ConfigOption = Path("configs/base.yaml"),
    oot_month: Annotated[str, typer.Option("--oot-month")] = "2024-03",
    n_trials: Annotated[int, typer.Option("--n-trials")] = 16,
    sla_ms: Annotated[float, typer.Option("--sla-ms")] = 12.0,
    report_path: Annotated[Path, typer.Option("--report")] = Path("reports/v0.3_hpo_conformal_report.md"),
) -> None:
    """Run v0.3 suite: Multi-Objective Optuna HPO, Split Conformal, MLflow Registry & report."""
    configure_logging()
    cfg = load_config(config)
    figures_dir = report_path.parent / "figures"
    uri = resolve_tracking_uri()

    p1 = download_month_parquet(cfg.data.train_month, cfg.data.raw_dir)
    p2 = download_month_parquet(cfg.data.val_month, cfg.data.raw_dir)
    p3 = download_month_parquet(oot_month, cfg.data.raw_dir)

    df1 = load_and_clean_trips(p1, cfg.data, seed=cfg.seed)
    df2 = load_and_clean_trips(p2, cfg.data, seed=cfg.seed)
    df3 = load_and_clean_trips(p3, cfg.data, seed=cfg.seed)

    splits = build_temporal_splits(df1, df2, df3)
    hpo = run_multi_objective_hpo(
        splits=splits,
        n_trials=n_trials,
        sla_ms=sla_ms,
        seed=cfg.seed,
        tracking_uri=uri,
        figures_dir=figures_dir,
    )

    p_cal_champ = np.asarray(hpo.champion_model.predict(splits.x_cal), dtype=np.float32)
    p_oot_champ = np.asarray(hpo.champion_model.predict(splits.x_oot), dtype=np.float32)
    p_oot_chall = np.asarray(hpo.challenger_model.predict(splits.x_oot), dtype=np.float32)

    champ_oot_rmse = float(root_mean_squared_error(splits.y_oot, p_oot_champ))
    chall_oot_rmse = float(root_mean_squared_error(splits.y_oot, p_oot_chall))

    curve = [
        evaluate_conformal(
            splits.y_cal, p_cal_champ, splits.y_oot, p_oot_champ, df_test=splits.oot_df, alpha=a
        )
        for a in (0.20, 0.10, 0.05)
    ]
    c90 = curve[1]
    plot_conformal_diagnostics(curve, c90, figures_dir / "v03_conformal_calibration.png")

    champ_reg = register_model_with_alias(
        model=hpo.champion_model,
        x_sample=splits.x_val,
        metrics={
            "val_rmse": hpo.champion.val_rmse,
            "oot_rmse": champ_oot_rmse,
            "p95_latency_ms": hpo.champion.p95_latency_ms,
            "conformal_90_coverage": c90.empirical_coverage,
        },
        params=hpo.champion.params,
        conformal=c90,
        alias="champion",
        tracking_uri=uri,
        artifacts_dir=cfg.data.artifacts_dir,
    )
    chall_reg = register_model_with_alias(
        model=hpo.challenger_model,
        x_sample=splits.x_val,
        metrics={
            "val_rmse": hpo.challenger.val_rmse,
            "oot_rmse": chall_oot_rmse,
            "p95_latency_ms": hpo.challenger.p95_latency_ms,
        },
        params=hpo.challenger.params,
        conformal=c90,
        alias="challenger",
        tracking_uri=uri,
        artifacts_dir=cfg.data.artifacts_dir,
    )

    out_md = generate_v03_report(
        hpo, curve, champ_oot_rmse, chall_oot_rmse, champ_reg, chall_reg, sla_ms, report_path
    )
    console.print(f"[bold green]Generated full v0.3 report:[/bold green] {out_md}")


@app.command(name="run-ct")
def run_ct(
    config: ConfigOption = Path("configs/base.yaml"),
    oot_month: Annotated[str, typer.Option("--oot-month")] = "2024-03",
    report_path: Annotated[Path, typer.Option("--report")] = Path("reports/v0.4_ct_pipeline_report.md"),
) -> None:
    """Run v0.4 Continuous Training DAG demonstrating both REJECT and APPROVE promotion gates."""
    configure_logging()
    cfg = load_config(config)
    figs = report_path.parent / "figures"

    # Run A: Intentionally weak challenger -> REJECTED
    weak_params = {
        "n_estimators": 10,
        "learning_rate": 0.05,
        "num_leaves": 7,
        "random_state": cfg.seed,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }
    rej_run = run_continuous_training_dag(
        cfg=cfg,
        oot_month=oot_month,
        challenger_params=weak_params,
        run_label="weak_challenger_reject",
        figures_dir=figs,
        fig_name="v04_promotion_gate_rejected.png",
    )

    # Run B: Strong challenger -> APPROVED + @champion/@rollback switch
    strong_params = {
        "n_estimators": 220,
        "learning_rate": 0.05,
        "num_leaves": 45,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "random_state": cfg.seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": -1,
        "verbose": -1,
    }
    app_run = run_continuous_training_dag(
        cfg=cfg,
        oot_month=oot_month,
        challenger_params=strong_params,
        run_label="strong_challenger_approve",
        figures_dir=figs,
        fig_name="v04_promotion_gate_approved.png",
    )

    out_md = generate_v04_report(rej_run, app_run, report_path)
    console.print(f"[bold green]Generated full v0.4 report:[/bold green] {out_md}")


@app.command(name="export-onnx")
def export_onnx(
    config: ConfigOption = Path("configs/base.yaml"),
    oot_month: Annotated[str, typer.Option("--oot-month")] = "2024-03",
    report_path: Annotated[Path, typer.Option("--report")] = Path("reports/v0.5_onnx_serving_report.md"),
) -> None:
    """Train & export @champion and @challenger to ONNX Runtime and benchmark speedup."""
    import lightgbm as lgb

    configure_logging()
    cfg = load_config(config)
    figs = report_path.parent / "figures"

    p1 = download_month_parquet(cfg.data.train_month, cfg.data.raw_dir)
    p2 = download_month_parquet(cfg.data.val_month, cfg.data.raw_dir)
    p3 = download_month_parquet(oot_month, cfg.data.raw_dir)
    splits = build_temporal_splits(
        load_and_clean_trips(p1, cfg.data, seed=cfg.seed),
        load_and_clean_trips(p2, cfg.data, seed=cfg.seed),
        load_and_clean_trips(p3, cfg.data, seed=cfg.seed),
    )

    champ_model = lgb.LGBMRegressor(
        n_estimators=220, learning_rate=0.05, num_leaves=45, random_state=cfg.seed, verbose=-1
    )
    champ_model.fit(splits.x_train, splits.y_train)

    chall_model = lgb.LGBMRegressor(
        n_estimators=120, learning_rate=0.06, num_leaves=31, random_state=cfg.seed + 1, verbose=-1
    )
    chall_model.fit(splits.x_train, splits.y_train)

    champ_onnx = export_lightgbm_to_onnx(
        champ_model, splits.x_train.shape[1], cfg.data.artifacts_dir / "champion.onnx"
    )
    export_lightgbm_to_onnx(chall_model, splits.x_train.shape[1], cfg.data.artifacts_dir / "challenger.onnx")

    bench = benchmark_onnx_vs_native(champ_model, champ_onnx, splits.x_oot[:512], figures_dir=figs)
    out_md = generate_v05_report(bench, report_path)
    console.print(f"[bold green]Generated full v0.5 report:[/bold green] {out_md}")


@app.command(name="monitor-drift")
def monitor_drift(
    config: ConfigOption = Path("configs/base.yaml"),
    current_month: Annotated[str, typer.Option("--current-month")] = "2024-06",
    report_path: Annotated[Path, typer.Option("--report")] = Path(
        "reports/v0.8_observability_drift_report.md"
    ),
) -> None:
    """Audit seasonal drift (Ref vs Current month) and test Closed-Loop Hysteresis + Cooldown."""
    configure_logging()
    cfg = load_config(config)
    figs = report_path.parent / "figures"

    p_ref = download_month_parquet(cfg.data.train_month, cfg.data.raw_dir)
    p_cur = download_month_parquet(current_month, cfg.data.raw_dir)
    df_ref = load_and_clean_trips(p_ref, cfg.data, seed=cfg.seed).with_columns(
        pl.col("tpep_pickup_datetime").dt.hour().alias("pickup_hour")
    )
    df_cur = load_and_clean_trips(p_cur, cfg.data, seed=cfg.seed).with_columns(
        pl.col("tpep_pickup_datetime").dt.hour().alias("pickup_hour")
    )

    cols = ["trip_distance", "duration_min", "passenger_count", "PULocationID", "pickup_hour"]
    drift_rep = run_drift_analysis(
        df_ref,
        df_cur,
        columns=cols,
        reference_label=cfg.data.train_month,
        current_label=current_month,
        figures_dir=figs,
    )
    save_drift_json(drift_rep, cfg.data.artifacts_dir / "drift_report.json")

    state_file = cfg.data.artifacts_dir / "retrain_state.json"
    if state_file.exists():
        state_file.unlink()
    d1 = evaluate_retrain_trigger(drift_rep, state_file=state_file, cooldown_hours=24.0, dry_run=True)
    d2 = evaluate_retrain_trigger(drift_rep, state_file=state_file, cooldown_hours=24.0, dry_run=True)

    out_md = generate_v08_report(drift_rep, d1, d2, report_path)
    console.print(f"[bold green]Generated full v0.8 report:[/bold green] {out_md}")


@app.command(name="audit-xai")
def audit_xai(
    config: ConfigOption = Path("configs/base.yaml"),
    oot_month: Annotated[str, typer.Option("--oot-month")] = "2024-03",
    report_path: Annotated[Path, typer.Option("--report")] = Path(
        "reports/v0.9_xai_fairness_llmops_report.md"
    ),
) -> None:
    """Run v0.9 suite: TreeSHAP Local+Global, Slice Fairness Audit, and AI Drift Copilot Evals."""
    import lightgbm as lgb

    configure_logging()
    cfg = load_config(config)
    figs = report_path.parent / "figures"

    p1 = download_month_parquet(cfg.data.train_month, cfg.data.raw_dir)
    p2 = download_month_parquet(cfg.data.val_month, cfg.data.raw_dir)
    p3 = download_month_parquet(oot_month, cfg.data.raw_dir)
    splits = build_temporal_splits(
        load_and_clean_trips(p1, cfg.data, seed=cfg.seed),
        load_and_clean_trips(p2, cfg.data, seed=cfg.seed),
        load_and_clean_trips(p3, cfg.data, seed=cfg.seed),
    )

    model = lgb.LGBMRegressor(
        n_estimators=180, learning_rate=0.05, num_leaves=40, random_state=cfg.seed, verbose=-1
    )
    model.fit(splits.x_train, splits.y_train)

    local_shap = explain_single_prediction(model, splits.x_oot[0], splits.feature_names, top_k=5)
    global_shap = compute_global_shap_importance(model, splits.x_oot[:5_000], splits.feature_names)
    y_pred = np.asarray(model.predict(splits.x_oot), dtype=np.float32)

    fairness = run_fairness_audit(
        splits.oot_df, splits.y_oot, y_pred, global_shap=global_shap, figures_dir=figs
    )

    drift_json_path = cfg.data.artifacts_dir / "drift_report.json"
    drift_payload = (
        json.loads(drift_json_path.read_text(encoding="utf-8"))
        if drift_json_path.exists()
        else {"domain_classifier_auc": 0.56, "features": []}
    )
    copilot_diag = analyze_drift_incident(drift_payload, use_remote_llm=False)
    eval_metrics = run_copilot_eval_suite()

    out_md = generate_v09_report(local_shap, global_shap, fairness, copilot_diag, eval_metrics, report_path)
    console.print(f"[bold green]Generated full v0.9 report:[/bold green] {out_md}")
