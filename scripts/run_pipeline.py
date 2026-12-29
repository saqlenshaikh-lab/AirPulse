#!/usr/bin/env python3
"""End-to-end data generation, cleaning audit, AQI model training, and figure export."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from airpulse.charts import export_readme_figures
from airpulse.cleaning import clean_air_quality_data
from airpulse.dataset_builder import generate_raw_multiyear_dataset
from airpulse.features import build_forecasting_frame
from airpulse.forecasting import save_forecast_bundle, train_and_evaluate_forecasters


def main() -> None:
    print("[1/5] Generating multi-year (2019-2024) raw urban air quality dataset...")
    raw_df = generate_raw_multiyear_dataset(
        start_date="2019-01-01",
        end_date="2024-12-31",
        seed=2024,
        inject_dirty_artifacts=True,
    )
    raw_path = ROOT / "data" / "raw" / "urban_air_quality_raw_2019_2024.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(raw_path, index=False)
    print(f"      Saved {len(raw_df):,} raw records -> {raw_path.relative_to(ROOT)}")

    print("[2/5] Running reproducible data cleaning, physical validation, & EPA AQI recomputation...")
    clean_df, audit = clean_air_quality_data(raw_df)
    clean_path = ROOT / "data" / "processed" / "urban_air_quality_clean_2019_2024.csv"
    audit_path = ROOT / "data" / "processed" / "cleaning_audit_report.json"
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(clean_path, index=False)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"      Cleaned {audit['raw_rows']:,} -> {audit['clean_rows']:,} rows | "
        f"Duplicates removed: {audit['duplicates_removed']} | "
        f"Neg drift fixed: {audit['negative_drift_values_repaired']} | "
        f"Glitches fixed: {audit['upper_bound_glitches_repaired']} | "
        f"Cells imputed: {audit['cells_imputed_total']}"
    )

    print("[3/5] Engineering leak-free temporal & atmospheric physics features...")
    feat_df = build_forecasting_frame(clean_df)
    print(f"      Modeling matrix ready: {len(feat_df):,} rows across {clean_df['region'].nunique()} regions")

    print("[4/5] Training & benchmarking Scikit-learn AQI regression models (Train: 2019-22, Val: 2023, Test: 2024)...")
    bench = train_and_evaluate_forecasters(feat_df, seed=42)
    for model_name, m in bench.metrics_test.items():
        print(
            f"      {model_name:<22} | Test MAE: {m['mae']:5.2f} | "
            f"RMSE: {m['rmse']:5.2f} | R²: {m['r2']:.4f} | Skill: {m['skill_vs_persistence']:+.3f}"
        )
    print(f"      Selected best model: {bench.best_model_name} (90% PI half-width: ±{bench.residual_interval_halfwidth_90:.2f} AQI)")

    bundle_path = save_forecast_bundle(bench, ROOT / "models" / "aqi_forecasters.joblib")
    preds_path = ROOT / "results" / "test_predictions_2024.csv"
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    bench.test_predictions_df.to_csv(preds_path, index=False)

    summary = {
        "best_model": bench.best_model_name,
        "residual_interval_halfwidth_90": bench.residual_interval_halfwidth_90,
        "validation_metrics_2023": bench.metrics_val,
        "test_metrics_2024": bench.metrics_test,
        "per_region_test_metrics_2024": bench.per_region_test_metrics,
        "top_12_features": dict(list(bench.feature_importances.items())[:12]),
    }
    bench_path = ROOT / "results" / "model_benchmark.json"
    bench_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"      Saved bundle -> {bundle_path.relative_to(ROOT)} and metrics -> {bench_path.relative_to(ROOT)}")

    print("[5/5] Exporting high-resolution diagnostic figures to assets/...")
    saved_figs = export_readme_figures(
        clean_df=clean_df,
        pred_df=bench.test_predictions_df,
        metrics_test=bench.metrics_test,
        best_model_name=bench.best_model_name,
        halfwidth_90=bench.residual_interval_halfwidth_90,
        assets_dir=ROOT / "assets",
    )
    for p in saved_figs:
        print(f"      Exported -> {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
