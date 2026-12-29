"""Unit tests for raw air quality data cleaning, physical validation, and auditing."""

from __future__ import annotations

from airpulse.cleaning import PHYSICAL_BOUNDS, clean_air_quality_data
from airpulse.dataset_builder import REGIONS, generate_raw_multiyear_dataset


def test_cleaning_pipeline_repairs_all_injected_dirty_artifacts() -> None:
    raw_df = generate_raw_multiyear_dataset(
        start_date="2021-01-01",
        end_date="2022-12-31",
        seed=101,
        inject_dirty_artifacts=True,
    )
    clean_df, audit = clean_air_quality_data(raw_df)

    # Exact deduplicated daily coverage: 730 days * 6 regions = 4,380 rows
    assert len(clean_df) == 730 * len(REGIONS)
    assert audit["remaining_missing_cells"] == 0
    assert audit["duplicates_removed"] > 0
    assert audit["negative_drift_values_repaired"] > 0
    assert audit["upper_bound_glitches_repaired"] > 0
    assert audit["mixed_date_formats_standardized"] > 0
    assert audit["region_string_fixes"] > 0

    # Canonical regions only, no duplicate (region, date) keys
    assert set(clean_df["region"].unique()) == set(REGIONS.keys())
    assert not clean_df.duplicated(subset=["region", "date"]).any()

    # Physical bounds & PM10 >= PM2.5 invariant satisfied everywhere
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        assert (clean_df[col] >= lo).all(), f"{col} violated lower bound {lo}"
        assert (clean_df[col] <= hi).all(), f"{col} violated upper bound {hi}"
    assert (clean_df["pm10_ugm3"] >= clean_df["pm25_ugm3"]).all()
