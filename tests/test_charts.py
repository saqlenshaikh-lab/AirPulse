"""Unit tests verifying Plotly dashboard figures build cleanly without errors."""

from __future__ import annotations

import plotly.graph_objects as go

from airpulse.charts import (
    make_aqi_timeseries_fig,
    make_correlation_heatmap_fig,
    make_feature_importance_fig,
    make_forecast_comparison_fig,
    make_regional_map_fig,
    make_seasonal_boxplot_fig,
    make_seasonal_heatmap_fig,
    make_ventilation_physics_fig,
)
from airpulse.cleaning import clean_air_quality_data
from airpulse.dataset_builder import generate_raw_multiyear_dataset
from airpulse.features import build_forecasting_frame
from airpulse.forecasting import train_and_evaluate_forecasters


def test_all_plotly_dashboard_figures_construct_validly() -> None:
    raw_df = generate_raw_multiyear_dataset(
        start_date="2021-01-01",
        end_date="2024-12-31",
        seed=55,
        inject_dirty_artifacts=False,
    )
    clean_df, _ = clean_air_quality_data(raw_df)
    feat_df = build_forecasting_frame(clean_df)
    bench = train_and_evaluate_forecasters(feat_df, seed=42)

    figs = [
        make_aqi_timeseries_fig(clean_df, rolling_days=14),
        make_seasonal_heatmap_fig(clean_df),
        make_seasonal_boxplot_fig(clean_df, metric="aqi"),
        make_regional_map_fig(clean_df),
        make_ventilation_physics_fig(clean_df),
        make_correlation_heatmap_fig(clean_df),
        make_forecast_comparison_fig(
            bench.test_predictions_df,
            region="Salt Lake Valley",
            model_name=bench.best_model_name,
            halfwidth_90=bench.residual_interval_halfwidth_90,
        ),
        make_feature_importance_fig(bench.feature_importances, top_n=10),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0
