"""Interactive Plotly figures for Streamlit and static Matplotlib exports for GitHub README."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]
REGION_PALETTE = {
    "Los Angeles Basin": "#2563eb",
    "Salt Lake Valley": "#7c3aed",
    "Phoenix Valley": "#ea580c",
    "Houston Ship Channel": "#0891b2",
    "Denver Front Range": "#059669",
    "Chicago Metro": "#475569",
}


# ---------------------------------------------------------------------------
# Interactive Plotly Figure Builders (used by Streamlit app.py)
# ---------------------------------------------------------------------------


def make_aqi_timeseries_fig(df: pd.DataFrame, rolling_days: int = 30) -> go.Figure:
    """Interactive multi-year AQI trend chart with rolling average and EPA bands."""
    fig = go.Figure()

    # Soft EPA background threshold bands
    fig.add_hrect(y0=0, y1=50, fillcolor="#16a34a", opacity=0.06, line_width=0)
    fig.add_hrect(y0=50, y1=100, fillcolor="#eab308", opacity=0.07, line_width=0)
    fig.add_hrect(y0=100, y1=150, fillcolor="#f97316", opacity=0.07, line_width=0)

    for region, grp in df.sort_values("date").groupby("region", sort=True):
        roll = grp["aqi"].rolling(window=rolling_days, min_periods=5).mean()
        color = REGION_PALETTE.get(str(region), "#2563eb")
        fig.add_trace(
            go.Scatter(
                x=grp["date"],
                y=roll,
                mode="lines",
                name=f"{region} ({rolling_days}d avg)",
                line={"width": 2.2, "color": color},
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "Date: %{x|%Y-%m-%d}<br>"
                    "Rolling AQI: %{y:.1f}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=f"Multi-Year Urban AQI Trends ({rolling_days}-Day Rolling Mean)",
        xaxis_title="Date",
        yaxis_title="US EPA Air Quality Index (AQI)",
        hovermode="x unified",
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        height=440,
        margin={"l": 50, "r": 25, "t": 75, "b": 45},
    )
    return fig


def make_seasonal_heatmap_fig(df: pd.DataFrame) -> go.Figure:
    """Year x Month AQI heatmap highlighting winter inversion vs. summer ozone peaks."""
    pivot = (
        df.groupby(["year", "month"], as_index=False)["aqi"]
        .mean()
        .pivot(index="year", columns="month", values="aqi")
    )
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    cols = [m for m in range(1, 13) if m in pivot.columns]
    z = pivot[cols].to_numpy()

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[month_names[m - 1] for m in cols],
            y=[str(y) for y in pivot.index],
            colorscale="YlOrRd",
            text=np.round(z, 1),
            texttemplate="%{text}",
            colorbar={"title": "Mean AQI"},
            hovertemplate="Year %{y}, %{x}<br>Mean AQI: %{z:.1f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Seasonal Pollution Calendar (Mean Monthly AQI Across Selected Regions)",
        xaxis_title="Month",
        yaxis_title="Year",
        template="plotly_white",
        height=360,
        margin={"l": 50, "r": 25, "t": 60, "b": 45},
    )
    return fig


def make_seasonal_boxplot_fig(df: pd.DataFrame, metric: str = "aqi") -> go.Figure:
    """Regional distribution across meteorological seasons."""
    label_map = {
        "aqi": "Composite AQI",
        "pm25_ugm3": "PM2.5 (µg/m³)",
        "pm10_ugm3": "PM10 (µg/m³)",
        "o3_ppb": "Ozone O₃ (ppb)",
        "no2_ppb": "NO₂ (ppb)",
    }
    fig = px.box(
        df,
        x="season",
        y=metric,
        color="region",
        category_orders={"season": SEASON_ORDER},
        color_discrete_map=REGION_PALETTE,
        points=False,
        title=f"Seasonal Distribution of {label_map.get(metric, metric)} by Urban Airshed",
        labels={"season": "Season", metric: label_map.get(metric, metric), "region": "Region"},
        template="plotly_white",
        height=430,
    )
    fig.update_layout(legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0})
    return fig


def make_regional_map_fig(df: pd.DataFrame) -> go.Figure:
    """US geographic bubble map comparing mean AQI, PM2.5, and O3 across monitoring basins."""
    summary = (
        df.groupby(["region", "climate_regime", "latitude", "longitude"], as_index=False)
        .agg(
            mean_aqi=("aqi", "mean"),
            p95_aqi=("aqi", lambda s: float(np.percentile(s, 95))),
            mean_pm25=("pm25_ugm3", "mean"),
            mean_o3=("o3_ppb", "mean"),
            unhealthy_days=("aqi", lambda s: int((s > 100).sum())),
        )
    )
    fig = px.scatter_geo(
        summary,
        lat="latitude",
        lon="longitude",
        size="mean_aqi",
        color="mean_aqi",
        hover_name="region",
        hover_data={
            "climate_regime": True,
            "mean_aqi": ":.1f",
            "p95_aqi": ":.1f",
            "mean_pm25": ":.1f",
            "mean_o3": ":.1f",
            "unhealthy_days": True,
            "latitude": False,
            "longitude": False,
        },
        scope="usa",
        color_continuous_scale="YlOrRd",
        size_max=34,
        title="Regional Air Quality Footprint Across Six Urban Monitoring Basins",
        template="plotly_white",
        height=430,
    )
    fig.update_geos(
        showland=True,
        landcolor="#f1f5f9",
        subunitcolor="#cbd5e1",
        lakecolor="#e0f2fe",
    )
    fig.update_layout(margin={"l": 10, "r": 10, "t": 55, "b": 10})
    return fig


def make_ventilation_physics_fig(df: pd.DataFrame) -> go.Figure:
    """Scatter plot demonstrating atmospheric box-model scaling: PM2.5 vs. Ventilation Coefficient."""
    sample = df.sample(n=min(2500, len(df)), random_state=42)
    fig = px.scatter(
        sample,
        x="ventilation_index_m2s",
        y="pm25_ugm3",
        color="season",
        category_orders={"season": SEASON_ORDER},
        opacity=0.45,
        hover_data=["region", "wind_speed_ms", "pbl_height_m", "aqi"],
        title="Boundary-Layer Dispersion Physics: PM2.5 vs. Ventilation Index (V = u · h_PBL)",
        labels={
            "ventilation_index_m2s": "Ventilation Coefficient V = u · h_PBL (m²/s)",
            "pm25_ugm3": "PM2.5 Concentration (µg/m³)",
            "season": "Season",
        },
        template="plotly_white",
        height=420,
    )
    fig.update_xaxes(range=[0, min(9500, float(sample["ventilation_index_m2s"].quantile(0.99)))])
    fig.update_yaxes(range=[0, min(120, float(sample["pm25_ugm3"].quantile(0.99)) + 10)])
    return fig


def make_correlation_heatmap_fig(df: pd.DataFrame) -> go.Figure:
    """Interactive correlation matrix linking meteorology and criteria pollutants."""
    cols = [
        "aqi",
        "pm25_ugm3",
        "pm10_ugm3",
        "o3_ppb",
        "no2_ppb",
        "temp_c",
        "humidity_pct",
        "wind_speed_ms",
        "pbl_height_m",
        "ventilation_index_m2s",
        "precip_mm",
    ]
    pretty = [
        "AQI",
        "PM2.5",
        "PM10",
        "O₃",
        "NO₂",
        "Temp",
        "Humidity",
        "Wind",
        "PBL Height",
        "Ventilation",
        "Precip",
    ]
    corr = df[cols].corr().to_numpy()
    fig = go.Figure(
        data=go.Heatmap(
            z=corr,
            x=pretty,
            y=pretty,
            zmin=-1.0,
            zmax=1.0,
            colorscale="RdBu_r",
            text=np.round(corr, 2),
            texttemplate="%{text}",
            colorbar={"title": "Pearson r"},
        )
    )
    fig.update_layout(
        title="Meteorology–Pollutant Correlation Matrix",
        template="plotly_white",
        height=460,
        margin={"l": 70, "r": 25, "t": 60, "b": 60},
    )
    return fig


def make_forecast_comparison_fig(
    pred_df: pd.DataFrame,
    region: str,
    model_name: str,
    halfwidth_90: float,
) -> go.Figure:
    """Interactive 2024 held-out forecast vs. actual AQI with 90% prediction band."""
    sub = pred_df[pred_df["region"] == region].sort_values("date")
    pred_col = f"pred_{model_name}" if f"pred_{model_name}" in sub.columns else "pred_best"
    y_hat = sub[pred_col].to_numpy(dtype=np.float64)
    upper = np.clip(y_hat + halfwidth_90, 0.0, 500.0)
    lower = np.clip(y_hat - halfwidth_90, 0.0, 500.0)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pd.concat([sub["date"], sub["date"][::-1]]),
            y=np.concatenate([upper, lower[::-1]]),
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.14)",
            line={"color": "rgba(255,255,255,0)"},
            name="90% Empirical Prediction Band",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub["date"],
            y=sub["actual_aqi"],
            mode="lines",
            name="Observed AQI",
            line={"color": "#0f172a", "width": 1.6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub["date"],
            y=y_hat,
            mode="lines",
            name=f"Forecast ({model_name})",
            line={"color": "#2563eb", "width": 2.0},
        )
    )
    fig.update_layout(
        title=f"2024 Out-of-Sample AQI Forecast — {region} ({model_name})",
        xaxis_title="Date (Held-Out 2024 Test Year)",
        yaxis_title="Daily US EPA AQI",
        hovermode="x unified",
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        height=430,
    )
    return fig


def make_feature_importance_fig(importances: Dict[str, float], top_n: int = 12) -> go.Figure:
    """Horizontal bar chart of top forecasting feature importances."""
    items = list(importances.items())[:top_n][::-1]
    labels = [k.replace("_", " ") for k, _ in items]
    vals = [v * 100.0 for _, v in items]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color="#2563eb",
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Top {top_n} Predictors Driving Next-Day AQI Forecasts",
        xaxis_title="Relative Feature Importance (%)",
        yaxis_title="",
        template="plotly_white",
        height=420,
        margin={"l": 150, "r": 50, "t": 60, "b": 45},
    )
    return fig


# ---------------------------------------------------------------------------
# Static Matplotlib Exporters (committed to assets/ for GitHub README)
# ---------------------------------------------------------------------------


def export_readme_figures(
    clean_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    metrics_test: Dict[str, Dict[str, float]],
    best_model_name: str,
    halfwidth_90: float,
    assets_dir: str | Path,
) -> List[Path]:
    """Export four high-resolution static charts to assets/ for GitHub README rendering."""
    out_dir = Path(assets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
        }
    )

    saved: List[Path] = []

    # 1. Seasonal AQI Trends (2019-2024)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)
    for region, grp in clean_df.sort_values("date").groupby("region", sort=True):
        roll = grp["aqi"].rolling(30, min_periods=10).mean()
        ax1.plot(grp["date"], roll, lw=1.6, label=region, color=REGION_PALETTE.get(str(region)))
    ax1.axhline(50, color="#16a34a", ls=":", lw=1.0, alpha=0.7)
    ax1.axhline(100, color="#f97316", ls=":", lw=1.0, alpha=0.7)
    ax1.set_title("Multi-Year Urban AQI Trends (30-Day Rolling Mean)", fontweight="bold")
    ax1.set_ylabel("US EPA AQI")
    ax1.set_xlabel("Year")
    ax1.grid(alpha=0.22)
    ax1.legend(fontsize=8, ncol=2, loc="upper right")

    pivot = (
        clean_df.groupby(["year", "month"], as_index=False)["aqi"]
        .mean()
        .pivot(index="year", columns="month", values="aqi")
    )
    im = ax2.imshow(pivot.to_numpy(), cmap="YlOrRd", aspect="auto")
    ax2.set_xticks(range(12))
    ax2.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax2.set_yticks(range(len(pivot.index)))
    ax2.set_yticklabels([str(y) for y in pivot.index])
    ax2.set_title("Mean Monthly AQI Heatmap (2019–2024)", fontweight="bold")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Year")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Mean AQI")
    p1 = out_dir / "seasonal_aqi_trends.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Regional Pollutant Comparison & Seasonal Profiles
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)
    reg_stats = clean_df.groupby("region", sort=True).agg(
        mean_aqi=("aqi", "mean"),
        winter_aqi=("aqi", lambda s: float(s[clean_df.loc[s.index, "season"] == "Winter"].mean())),
        summer_aqi=("aqi", lambda s: float(s[clean_df.loc[s.index, "season"] == "Summer"].mean())),
        mean_pm25=("pm25_ugm3", "mean"),
        mean_o3=("o3_ppb", "mean"),
    )
    x = np.arange(len(reg_stats))
    w = 0.36
    ax1.bar(x - w / 2, reg_stats["winter_aqi"], width=w, color="#2563eb", label="Winter Mean AQI")
    ax1.bar(x + w / 2, reg_stats["summer_aqi"], width=w, color="#ea580c", label="Summer Mean AQI")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r.replace(" ", "\n") for r in reg_stats.index], fontsize=8.5)
    ax1.set_ylabel("Mean AQI")
    ax1.set_title("Winter Inversions vs. Summer Photochemical Ozone", fontweight="bold")
    ax1.grid(axis="y", alpha=0.22)
    ax1.legend()

    dom_counts = (
        clean_df.groupby(["region", "dominant_pollutant"]).size().unstack(fill_value=0)
    )
    dom_pct = dom_counts.div(dom_counts.sum(axis=1), axis=0) * 100.0
    bottom = np.zeros(len(dom_pct))
    dom_colors = {"PM2.5": "#dc2626", "O3": "#f59e0b", "PM10": "#7c3aed", "NO2": "#0891b2", "SO2": "#475569", "CO": "#10b981"}
    for col in dom_pct.columns:
        ax2.bar(
            range(len(dom_pct)),
            dom_pct[col],
            bottom=bottom,
            label=col,
            color=dom_colors.get(col, "#64748b"),
            width=0.58,
        )
        bottom += dom_pct[col].to_numpy()
    ax2.set_xticks(range(len(dom_pct)))
    ax2.set_xticklabels([r.replace(" ", "\n") for r in dom_pct.index], fontsize=8.5)
    ax2.set_ylabel("Share of Days (%)")
    ax2.set_title("Dominant EPA Criteria Pollutant by Region", fontweight="bold")
    ax2.legend(title="Pollutant", loc="upper right", fontsize=8)
    ax2.grid(axis="y", alpha=0.22)
    p2 = out_dir / "regional_pollutant_comparison.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. 2024 Chronological AQI Forecast Performance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)
    slc = pred_df[pred_df["region"] == "Salt Lake Valley"].sort_values("date")
    ax1.fill_between(
        slc["date"],
        slc["pred_lower_90"],
        slc["pred_upper_90"],
        color="#2563eb",
        alpha=0.16,
        label="90% Prediction Interval",
    )
    ax1.plot(slc["date"], slc["actual_aqi"], color="#0f172a", lw=1.2, alpha=0.85, label="Observed AQI")
    ax1.plot(slc["date"], slc["pred_best"], color="#2563eb", lw=1.6, label=f"{best_model_name} Forecast")
    ax1.set_title("Held-Out 2024 AQI Forecast (Salt Lake Valley)", fontweight="bold")
    ax1.set_ylabel("Daily AQI")
    ax1.set_xlabel("2024 Test Year")
    ax1.grid(alpha=0.22)
    ax1.legend(fontsize=8.5)

    model_names = list(metrics_test.keys())
    rmses = [metrics_test[m]["rmse"] for m in model_names]
    r2s = [metrics_test[m]["r2"] for m in model_names]
    colors = ["#94a3b8" if "Persistence" in m else ("#2563eb" if m == best_model_name else "#60a5fa") for m in model_names]
    pretty_models = {
        "Persistence_Baseline": "Persistence\nBaseline",
        "Ridge": "Ridge",
        "RandomForest": "Random\nForest",
        "GradientBoosting": "Gradient\nBoosting",
        "HistGradientBoosting": "HistGradient\nBoosting",
    }
    bars = ax2.bar(
        [pretty_models.get(m, m.replace("_", "\n")) for m in model_names],
        rmses,
        color=colors,
        width=0.55,
    )
    ax2.set_ylabel("Held-Out 2024 Test RMSE (AQI points)")
    ax2.set_title("Chronological Model Benchmark (Lower RMSE is Better)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.22)
    for bar, rmse_val, r2_val in zip(bars, rmses, r2s):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            rmse_val + 0.35,
            f"{rmse_val:.2f}\n(R²={r2_val:.2f})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
    ax2.set_ylim(0, max(rmses) * 1.22)
    p3 = out_dir / "aqi_forecast_performance.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Atmospheric Physics Diagnostics (Ventilation Scaling & Correlation)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)
    slc_all = clean_df[clean_df["region"] == "Salt Lake Valley"].copy()
    vent = slc_all["ventilation_index_m2s"].to_numpy()
    pm25 = slc_all["pm25_ugm3"].to_numpy()
    is_win = slc_all["season"] == "Winter"
    ax1.scatter(vent[~is_win], pm25[~is_win], s=10, alpha=0.35, color="#60a5fa", label="Spring/Summer/Autumn")
    ax1.scatter(vent[is_win], pm25[is_win], s=14, alpha=0.55, color="#dc2626", label="Winter Cold-Pool Inversions")
    # Overlay empirical binned median trend curve
    bins = np.quantile(vent, np.linspace(0.02, 0.96, 16))
    bx, by = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (vent >= lo) & (vent < hi)
        if np.sum(m) >= 10:
            bx.append(float(np.median(vent[m])))
            by.append(float(np.median(pm25[m])))
    ax1.plot(bx, by, color="#0f172a", lw=2.2, label="Binned Median (C ∝ V⁻ᵞ)")
    ax1.set_xlim(0, float(np.percentile(vent, 98)))
    ax1.set_ylim(0, float(np.percentile(pm25, 99)) + 5)
    ax1.set_xlabel("Ventilation Coefficient V = u · h_PBL (m²/s)")
    ax1.set_ylabel("PM2.5 (µg/m³)")
    ax1.set_title("Boundary-Layer Box-Model Dispersion (Salt Lake Valley)", fontweight="bold")
    ax1.grid(alpha=0.22)
    ax1.legend(fontsize=8.5)

    corr_cols = ["aqi", "pm25_ugm3", "o3_ppb", "no2_ppb", "temp_c", "wind_speed_ms", "pbl_height_m", "precip_mm"]
    corr_lbls = ["AQI", "PM2.5", "O₃", "NO₂", "Temp", "Wind", "PBL", "Precip"]
    cmat = clean_df[corr_cols].corr().to_numpy()
    im2 = ax2.imshow(cmat, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax2.set_xticks(range(len(corr_lbls)))
    ax2.set_yticks(range(len(corr_lbls)))
    ax2.set_xticklabels(corr_lbls, rotation=35, ha="right", fontsize=8.5)
    ax2.set_yticklabels(corr_lbls, fontsize=8.5)
    for i in range(len(corr_lbls)):
        for j in range(len(corr_lbls)):
            ax2.text(
                j,
                i,
                f"{cmat[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if abs(cmat[i, j]) > 0.55 else "#0f172a",
            )
    ax2.set_title("Meteorology–Pollutant Pearson Correlation Matrix", fontweight="bold")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    p4 = out_dir / "meteorology_correlation_physics.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    return saved
