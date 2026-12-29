"""Integration tests for leak-free feature engineering and chronological AQI forecasting."""

from __future__ import annotations

from airpulse.cleaning import clean_air_quality_data
from airpulse.dataset_builder import generate_raw_multiyear_dataset
from airpulse.features import build_forecasting_frame
from airpulse.forecasting import (
    chronological_split,
    predict_single_scenario,
    train_and_evaluate_forecasters,
)


def test_chronological_split_has_zero_temporal_leakage() -> None:
    raw_df = generate_raw_multiyear_dataset(
        start_date="2020-01-01",
        end_date="2024-12-31",
        seed=7,
        inject_dirty_artifacts=False,
    )
    clean_df, _ = clean_air_quality_data(raw_df)
    feat_df = build_forecasting_frame(clean_df)
    train_df, val_df, test_df = chronological_split(feat_df, val_year=2023, test_year=2024)

    assert train_df["date"].max() < val_df["date"].min()
    assert val_df["date"].max() < test_df["date"].min()


def test_forecasters_beat_persistence_baseline_and_support_live_simulation() -> None:
    raw_df = generate_raw_multiyear_dataset(
        start_date="2020-01-01",
        end_date="2024-12-31",
        seed=2024,
        inject_dirty_artifacts=True,
    )
    clean_df, _ = clean_air_quality_data(raw_df)
    feat_df = build_forecasting_frame(clean_df)
    bench = train_and_evaluate_forecasters(feat_df, seed=42)

    best_m = bench.metrics_test[bench.best_model_name]
    pers_m = bench.metrics_test["Persistence_Baseline"]
    assert best_m["rmse"] < pers_m["rmse"]
    assert best_m["r2"] > 0.60
    assert best_m["skill_vs_persistence"] > 0.10

    # Verify live what-if atmospheric scenario forecast sensitivity to ventilation
    best_model = bench.models[bench.best_model_name]
    stagnant = predict_single_scenario(
        model=best_model,
        region="Salt Lake Valley",
        month=1,
        is_weekend=False,
        temp_c=-2.0,
        humidity_pct=65.0,
        wind_speed_ms=0.9,
        precip_mm=0.0,
        pbl_height_m=210.0,
        yesterday_aqi=95.0,
        rolling_7d_aqi=88.0,
        yesterday_pm25=34.0,
        yesterday_o3=28.0,
    )
    ventilated = predict_single_scenario(
        model=best_model,
        region="Salt Lake Valley",
        month=1,
        is_weekend=False,
        temp_c=4.0,
        humidity_pct=45.0,
        wind_speed_ms=7.5,
        precip_mm=12.0,
        pbl_height_m=1250.0,
        yesterday_aqi=95.0,
        rolling_7d_aqi=88.0,
        yesterday_pm25=34.0,
        yesterday_o3=28.0,
    )
    assert 0.0 <= stagnant["predicted_aqi"] <= 500.0
    assert stagnant["predicted_aqi"] > ventilated["predicted_aqi"]
