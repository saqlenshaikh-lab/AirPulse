"""AirPulse — Interactive Urban Air Quality Analysis & AQI Forecasting Dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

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
from airpulse.dataset_builder import REGIONS, generate_raw_multiyear_dataset
from airpulse.epa_aqi import aqi_to_category, aqi_to_color
from airpulse.features import build_forecasting_frame
from airpulse.forecasting import (
    load_forecast_bundle,
    predict_single_scenario,
    save_forecast_bundle,
    train_and_evaluate_forecasters,
)


st.set_page_config(
    page_title="AirPulse | Urban Air Quality & AQI Forecast",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading & preparing multi-year air quality dataset...")
def load_or_build_data():
    raw_path = ROOT / "data" / "raw" / "urban_air_quality_raw_2019_2024.csv"
    clean_path = ROOT / "data" / "processed" / "urban_air_quality_clean_2019_2024.csv"
    audit_path = ROOT / "data" / "processed" / "cleaning_audit_report.json"

    if clean_path.exists() and audit_path.exists():
        clean_df = pd.read_csv(clean_path, parse_dates=["date"])
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        return clean_df, audit

    raw_df = generate_raw_multiyear_dataset(seed=2024, inject_dirty_artifacts=True)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(raw_path, index=False)

    clean_df, audit = clean_air_quality_data(raw_df)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(clean_path, index=False)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return clean_df, audit


@st.cache_resource(show_spinner="Loading AQI regression forecasting models...")
def load_or_train_models(clean_df: pd.DataFrame):
    bundle_path = ROOT / "models" / "aqi_forecasters.joblib"
    preds_path = ROOT / "results" / "test_predictions_2024.csv"

    if bundle_path.exists() and preds_path.exists():
        bundle = load_forecast_bundle(bundle_path)
        preds_df = pd.read_csv(preds_path, parse_dates=["date"])
        return bundle, preds_df

    feat_df = build_forecasting_frame(clean_df)
    res = train_and_evaluate_forecasters(feat_df, seed=42)
    save_forecast_bundle(res, bundle_path)
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    res.test_predictions_df.to_csv(preds_path, index=False)
    bundle = load_forecast_bundle(bundle_path)
    return bundle, res.test_predictions_df


def main() -> None:
    clean_df, audit = load_or_build_data()
    bundle, preds_df = load_or_train_models(clean_df)

    st.title("AirPulse — Urban Air Quality Analysis & AQI Forecasting")
    st.caption(
        "Multi-year (2019–2024) atmospheric boundary-layer dispersion analytics, US EPA AQI "
        "monitoring, and chronological Scikit-learn regression forecasting."
    )

    # Sidebar Controls
    with st.sidebar:
        st.header("Dashboard Filters")
        all_regions = sorted(clean_df["region"].unique().tolist())
        selected_regions = st.multiselect(
            "Urban Monitoring Basins",
            options=all_regions,
            default=all_regions,
        )
        if not selected_regions:
            selected_regions = all_regions

        min_date = clean_df["date"].min().date()
        max_date = clean_df["date"].max().date()
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_d, end_d = date_range
        else:
            start_d, end_d = min_date, max_date

        rolling_window = st.slider("Rolling Trend Window (Days)", min_value=7, max_value=90, value=30, step=7)
        focus_metric = st.selectbox(
            "Seasonal Distribution Metric",
            options=["aqi", "pm25_ugm3", "pm10_ugm3", "o3_ppb", "no2_ppb"],
            format_func=lambda x: {
                "aqi": "Composite US EPA AQI",
                "pm25_ugm3": "PM2.5 (µg/m³)",
                "pm10_ugm3": "PM10 (µg/m³)",
                "o3_ppb": "Ozone O₃ (ppb)",
                "no2_ppb": "NO₂ (ppb)",
            }[x],
        )

    filtered = clean_df[
        (clean_df["region"].isin(selected_regions))
        & (clean_df["date"].dt.date >= start_d)
        & (clean_df["date"].dt.date <= end_d)
    ].copy()

    # Executive KPI Header
    mean_aqi = float(filtered["aqi"].mean())
    p95_aqi = float(filtered["aqi"].quantile(0.95))
    pct_good = float((filtered["aqi"] <= 50).mean() * 100.0)
    pct_unhealthy = float((filtered["aqi"] > 100).mean() * 100.0)
    dom_pollutant = str(filtered["dominant_pollutant"].mode().iloc[0])

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Mean AQI", f"{mean_aqi:.1f}", aqi_to_category(mean_aqi))
    k2.metric("95th Percentile AQI", f"{p95_aqi:.1f}")
    k3.metric("Good Air Days (≤50)", f"{pct_good:.1f}%")
    k4.metric("Unhealthy+ Days (>100)", f"{pct_unhealthy:.1f}%")
    k5.metric("Dominant Pollutant", dom_pollutant)

    tab_trends, tab_regional, tab_forecast, tab_simulator, tab_audit = st.tabs(
        [
            "Seasonal & Temporal Trends",
            "Regional & Atmospheric Physics",
            "AQI Forecasting Lab",
            "What-If Scenario Forecaster",
            "Data Cleaning Audit",
        ]
    )

    with tab_trends:
        st.plotly_chart(make_aqi_timeseries_fig(filtered, rolling_days=rolling_window), use_container_width=True)
        c1, c2 = st.columns([1.0, 1.15])
        with c1:
            st.plotly_chart(make_seasonal_heatmap_fig(filtered), use_container_width=True)
        with c2:
            st.plotly_chart(make_seasonal_boxplot_fig(filtered, metric=focus_metric), use_container_width=True)

    with tab_regional:
        st.plotly_chart(make_regional_map_fig(filtered), use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(make_ventilation_physics_fig(filtered), use_container_width=True)
        with c2:
            st.plotly_chart(make_correlation_heatmap_fig(filtered), use_container_width=True)

        st.subheader("Regional Summary Statistics")
        reg_tbl = (
            filtered.groupby(["region", "climate_regime"], as_index=False)
            .agg(
                Mean_AQI=("aqi", "mean"),
                Max_AQI=("aqi", "max"),
                Mean_PM25=("pm25_ugm3", "mean"),
                Mean_O3=("o3_ppb", "mean"),
                Mean_NO2=("no2_ppb", "mean"),
                Mean_Ventilation=("ventilation_index_m2s", "mean"),
            )
            .round(2)
        )
        st.dataframe(reg_tbl, use_container_width=True, hide_index=True)

    with tab_forecast:
        st.subheader("Chronological Regression Benchmark (Train: 2019–2022 | Val: 2023 | Test: 2024)")
        metrics_df = pd.DataFrame.from_dict(bundle["metrics_test"], orient="index").reset_index()
        metrics_df = metrics_df.rename(columns={"index": "Model"})
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        fc1, fc2 = st.columns(2)
        with fc1:
            forecast_region = st.selectbox("Inspect Region Forecast", options=all_regions, index=all_regions.index("Salt Lake Valley") if "Salt Lake Valley" in all_regions else 0)
        with fc2:
            model_options = list(bundle["models"].keys())
            default_idx = model_options.index(bundle["best_model_name"])
            selected_model = st.selectbox("Select Regression Model", options=model_options, index=default_idx)

        st.plotly_chart(
            make_forecast_comparison_fig(
                preds_df,
                region=forecast_region,
                model_name=selected_model,
                halfwidth_90=float(bundle["residual_interval_halfwidth_90"]),
            ),
            use_container_width=True,
        )
        st.plotly_chart(make_feature_importance_fig(bundle["feature_importances"]), use_container_width=True)

    with tab_simulator:
        st.subheader("Interactive Atmospheric Boundary-Layer AQI Forecaster")
        st.write(
            "Adjust meteorological conditions and boundary-layer ventilation parameters to simulate "
            "next-day AQI using the trained "
            f"**{bundle['best_model_name']}** regression model."
        )
        s1, s2, s3 = st.columns(3)
        with s1:
            sim_region = st.selectbox("Basin / Region", options=list(REGIONS.keys()), key="sim_reg")
            sim_month = st.slider("Month", 1, 12, 1)
            sim_weekend = st.checkbox("Weekend (Reduced Commuter Traffic)", value=False)
            sim_temp = st.slider("Temperature (°C)", -15.0, 45.0, 2.0, 0.5)
        with s2:
            sim_wind = st.slider("Wind Speed u (m/s)", 0.5, 12.0, 1.8, 0.1)
            sim_pbl = st.slider("Boundary Layer Height h_PBL (m)", 150.0, 2000.0, 320.0, 20.0)
            sim_humidity = st.slider("Relative Humidity (%)", 10.0, 98.0, 60.0, 1.0)
            sim_precip = st.slider("Precipitation (mm)", 0.0, 35.0, 0.0, 0.5)
        with s3:
            sim_yest_aqi = st.slider("Yesterday's AQI", 10.0, 220.0, 88.0, 1.0)
            sim_roll7 = st.slider("7-Day Rolling Mean AQI", 10.0, 200.0, 76.0, 1.0)
            sim_pm25 = st.slider("Yesterday's PM2.5 (µg/m³)", 2.0, 150.0, 29.0, 1.0)
            sim_o3 = st.slider("Yesterday's O₃ (ppb)", 10.0, 120.0, 38.0, 1.0)

        sim_out = predict_single_scenario(
            model=bundle["models"][bundle["best_model_name"]],
            region=sim_region,
            month=sim_month,
            is_weekend=sim_weekend,
            temp_c=sim_temp,
            humidity_pct=sim_humidity,
            wind_speed_ms=sim_wind,
            precip_mm=sim_precip,
            pbl_height_m=sim_pbl,
            yesterday_aqi=sim_yest_aqi,
            rolling_7d_aqi=sim_roll7,
            yesterday_pm25=sim_pm25,
            yesterday_o3=sim_o3,
            interval_halfwidth_90=float(bundle["residual_interval_halfwidth_90"]),
        )

        st.markdown(
            f"""
            <div style="padding:1.1rem;border-radius:10px;border-left:8px solid {sim_out['color']};background-color:#f8fafc;margin-top:0.8rem;">
              <h3 style="margin:0;color:#0f172a;">Forecasted Next-Day AQI: {sim_out['predicted_aqi']} — {sim_out['category']}</h3>
              <p style="margin:0.35rem 0 0 0;color:#334155;">
                90% Empirical Prediction Interval: <b>[{sim_out['lower_90']}, {sim_out['upper_90']}]</b> &nbsp;|&nbsp;
                Ventilation Index (<i>u · h<sub>PBL</sub></i>): <b>{sim_out['ventilation_index_m2s']} m²/s</b>
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_audit:
        st.subheader("Raw-to-Clean Data Quality Audit Report")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Raw Records", f"{audit['raw_rows']:,}")
        a2.metric("Clean Records", f"{audit['clean_rows']:,}")
        a3.metric("Duplicates Removed", f"{audit['duplicates_removed']:,}")
        a4.metric("Cells Imputed", f"{audit['cells_imputed_total']:,}")

        a5, a6, a7, a8 = st.columns(4)
        a5.metric("Negative Drift Repaired", f"{audit['negative_drift_values_repaired']:,}")
        a6.metric("Upper Glitches Repaired", f"{audit['upper_bound_glitches_repaired']:,}")
        a7.metric("Date Formats Fixed", f"{audit['mixed_date_formats_standardized']:,}")
        a8.metric("Remaining Missing Cells", f"{audit['remaining_missing_cells']}")

        st.subheader("Per-Channel Anomaly Breakdown")
        anom_df = pd.DataFrame.from_dict(audit["per_column_anomalies"], orient="index").reset_index()
        anom_df = anom_df.rename(columns={"index": "Sensor Channel"})
        st.dataframe(anom_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
