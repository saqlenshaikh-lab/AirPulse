"""Unit tests for US EPA 40 CFR Part 58 Appendix G piecewise-linear AQI calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from airpulse.epa_aqi import (
    aqi_to_category,
    aqi_to_color,
    compute_composite_aqi_df,
    compute_sub_index,
)


def test_epa_pm25_breakpoints_exact_values() -> None:
    # Updated 2024 US EPA PM2.5 breakpoints: 0 -> 0, 9.0 -> 50, 35.4 -> 100, 55.4 -> 150
    assert compute_sub_index("pm25_ugm3", 0.0) == 0.0
    assert compute_sub_index("pm25_ugm3", 9.0) == 50.0
    assert compute_sub_index("pm25_ugm3", 35.4) == 100.0
    assert compute_sub_index("pm25_ugm3", 55.4) == 150.0
    assert compute_sub_index("pm25_ugm3", 125.4) == 200.0


def test_epa_o3_and_vectorized_inputs() -> None:
    vals = np.array([0.0, 54.0, 70.0, 85.0])
    out = compute_sub_index("o3_ppb", vals)
    assert out.tolist() == [0.0, 50.0, 100.0, 150.0]


def test_composite_aqi_selects_dominant_pollutant_and_category() -> None:
    df = pd.DataFrame(
        {
            "pm25_ugm3": [8.0, 45.0, 10.0],
            "pm10_ugm3": [20.0, 80.0, 30.0],
            "o3_ppb": [30.0, 40.0, 78.0],
            "no2_ppb": [15.0, 20.0, 22.0],
            "so2_ppb": [3.0, 4.0, 3.0],
            "co_ppm": [0.4, 0.8, 0.5],
        }
    )
    res = compute_composite_aqi_df(df)
    assert res["dominant_pollutant"].tolist() == ["PM2.5", "PM2.5", "O3"]
    assert res["aqi_category"].tolist() == [
        "Good",
        "Unhealthy for Sensitive Groups",
        "Unhealthy for Sensitive Groups",
    ]
    assert aqi_to_category(75) == "Moderate"
    assert aqi_to_color(175) == "#dc2626"


def test_unknown_pollutant_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported pollutant"):
        compute_sub_index("ch4_ppm", 12.0)
