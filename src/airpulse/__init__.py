"""AirPulse: Multi-Year Urban Air Quality Analysis & AQI Forecasting Dashboard."""

from airpulse.cleaning import clean_air_quality_data
from airpulse.dataset_builder import REGIONS, generate_raw_multiyear_dataset
from airpulse.epa_aqi import (
    AQI_CATEGORIES,
    aqi_to_category,
    aqi_to_color,
    compute_composite_aqi_df,
    compute_sub_index,
)
from airpulse.features import build_forecasting_frame, get_feature_columns
from airpulse.forecasting import (
    ForecastBenchmarkResult,
    load_forecast_bundle,
    predict_single_scenario,
    save_forecast_bundle,
    train_and_evaluate_forecasters,
)

__all__ = [
    "AQI_CATEGORIES",
    "REGIONS",
    "ForecastBenchmarkResult",
    "aqi_to_category",
    "aqi_to_color",
    "build_forecasting_frame",
    "clean_air_quality_data",
    "compute_composite_aqi_df",
    "compute_sub_index",
    "generate_raw_multiyear_dataset",
    "get_feature_columns",
    "load_forecast_bundle",
    "predict_single_scenario",
    "save_forecast_bundle",
    "train_and_evaluate_forecasters",
]

__version__ = "1.0.0"
