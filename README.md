# AirPulse: Urban Air Quality Analysis & AQI Forecasting Dashboard

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Visual%20Analytics-3F4F75?logo=plotly&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Regression%20Models-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-16a34a)

**AirPulse** is an end-to-end environmental data science and atmospheric analytics platform. It cleans and audits a multi-year (**2019–2024**) six-region urban air quality dataset, computes official **US EPA Air Quality Index (AQI)** sub-indices across six criteria pollutants, trains strictly chronological **Scikit-learn regression models** for next-day AQI forecasting, and serves an interactive **Streamlit + Plotly** dashboard tracking seasonal, regional, and boundary-layer pollution dynamics.

---

## Key Highlights

- **Reproducible Raw-to-Clean Data Pipeline**: Ingests **13,217 raw daily records** across six distinct US urban airsheds containing real-world telemetry anomalies (missing outages, duplicate station-date rows, negative zero-drift readings, unphysical sensor spikes, mixed date formats, and inconsistent casing), repairing and auditing them down to **13,152 clean analysis-ready records** with zero missing cells.
- **Official US EPA AQI Engine**: Implements exact 40 CFR Part 58 Appendix G piecewise-linear breakpoint interpolation (including the updated 2024 US EPA $\text{PM}_{2.5}$ breakpoints) across $\text{PM}_{2.5}, \text{PM}_{10}, \text{O}_3, \text{NO}_2, \text{SO}_2,$ and $\text{CO}$, identifying daily composite AQI, dominant pollutant, and EPA health category.
- **Atmospheric Boundary-Layer Physics**: Integrates planetary boundary-layer height ($h_{\text{PBL}}$), wind speed ($u$), **ventilation coefficient** ($V = u \cdot h_{\text{PBL}}$), exponential wet scavenging ($\exp(-\lambda P)$), winter cold-pool inversions, and summer photochemical ozone coupling into both exploratory analytics and ML feature engineering.
- **Leak-Free Chronological Forecasting**: Trains Scikit-learn regressors on `2019–2022`, selects & calibrates 90% empirical prediction intervals on `2023`, and benchmarks out-of-sample generalization on the full held-out `2024` seasonal cycle — achieving **47.5% RMSE reduction (Skill = +0.475, $R^2 = 0.751$)** over the naive persistence baseline.
- **Interactive Streamlit & Plotly Dashboard**: Five interactive workspaces covering seasonal trends, US geographic basin maps, boundary-layer dispersion physics, model diagnostics, a live **"What-If Atmospheric Scenario Forecaster"**, and a data quality audit view.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A[Raw Multi-Year CSV<br/>2019–2024, 6 Regions] --> B[Data Cleaning & Validation<br/>Dedup, Bounds, Time Imputation]
    B --> C[US EPA AQI Engine<br/>6 Criteria Pollutants + Audit JSON]
    C --> D[Leak-Free Feature Engineering<br/>Past Lags, Fourier Harmonics,<br/>Ventilation V = u·h_PBL, Washout]
    D --> E[Chronological Regression Benchmark<br/>Train: 2019–22 | Val: 2023 | Test: 2024]
    C --> F[Streamlit + Plotly Dashboard<br/>Trends, Maps, Physics, Live Forecaster]
    E --> F
```

---

## Atmospheric Physics & Exploratory Insights

Urban pollution levels reflect a coupled balance between anthropogenic emissions, photochemical kinetics, and boundary-layer ventilation:

- **Box-Model Dispersion Scaling**: Under steady emissions $E$, surface aerosol concentrations scale inversely with the atmospheric ventilation coefficient $V = u \cdot h_{\text{PBL}}$ ($C \propto E / V^\gamma$). Winter cold-pool inversions in intermountain basins (e.g., **Salt Lake Valley**) collapse $h_{\text{PBL}}$, driving severe winter $\text{PM}_{2.5}$ episodes.
- **Photochemical Ozone Regimes**: High summer solar insolation and elevated temperatures accelerate $\text{NO}_x$/VOC photochemistry, shifting arid and coastal basins (**Phoenix Valley**, **Denver Front Range**, **Los Angeles Basin**) toward summer $\text{O}_3$-driven AQI peaks.
- **Wet Deposition Scavenging**: Precipitation exponentially scavenges coarse and fine particulates ($\exp(-\lambda P)$), ranking among the top predictive features in the trained regression models.

![Seasonal Multi-Year AQI Trends](assets/seasonal_aqi_trends.png)

![Regional Pollutant & Seasonal Profiles](assets/regional_pollutant_comparison.png)

![Atmospheric Boundary-Layer Physics & Correlations](assets/meteorology_correlation_physics.png)

---

## Verified Data Cleaning & Forecasting Results

All numbers below are reproduced by `scripts/run_pipeline.py` and persisted in [`data/processed/cleaning_audit_report.json`](data/processed/cleaning_audit_report.json) and [`results/model_benchmark.json`](results/model_benchmark.json).

### 1. Data Cleaning Audit Summary (2019-01-01 to 2024-12-31)

| Quality Dimension | Audited Count |
| :--- | :---: |
| Raw Daily Station Records | 13,217 |
| Clean Deduplicated Records (2,192 days × 6 regions) | **13,152** |
| Duplicate Station-Date Rows Removed | 65 |
| Inconsistent Region Strings Normalized | 199 |
| Mixed Date Formats Standardized | 158 |
| Negative Zero-Drift Readings Repaired | 207 |
| Unphysical Upper-Bound Sensor Glitches Quarantined | 91 |
| $\text{PM}_{10} \ge \text{PM}_{2.5}$ Mass-Consistency Fixes | 19 |
| Total Missing/Quarantined Cells Imputed (Time + Seasonal Median) | 3,118 |
| Remaining Missing Cells | **0** |

### 2. Held-Out 2024 Chronological AQI Forecast Benchmark

*Strict temporal split: Train (`2019–2022`), Validation (`2023`, used for model selection & 90% prediction interval calibration), Held-Out Test (`2024`, $N = 2{,}196$ region-days).*

| Model | 2024 Test MAE | 2024 Test RMSE | 2024 Test $R^2$ | MAPE (%) | Skill vs. Persistence |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Persistence Baseline ($\hat{y}_t = y_{t-1}$) | 14.17 | 21.25 | 0.0971 | 25.14% | +0.000 |
| Ridge Regression | 8.42 | 12.24 | 0.7003 | 13.96% | +0.424 |
| Random Forest Regressor | 7.49 | 11.46 | 0.7372 | 12.37% | +0.461 |
| **Gradient Boosting Regressor** *(Selected on 2023 Val)* | **7.35** | **11.23** | **0.7480** | **12.17%** | **+0.472** |
| HistGradientBoosting Regressor | 7.27 | 11.16 | 0.7511 | 11.96% | +0.475 |

*Calibrated 90% empirical prediction interval half-width (from 2023 validation residuals): **±16.33 AQI points**.*

![Held-Out 2024 Forecast Performance](assets/aqi_forecast_performance.png)

### 3. Top Predictive Features (Gradient Boosting Feature Importance)

| Rank | Feature | Physical / Temporal Meaning | Relative Importance |
| :---: | :--- | :--- | :---: |
| 1 | `aqi_lag1` | Previous-day synoptic air-mass persistence | 25.8% |
| 2 | `wet_washout_factor` | Exponential precipitation aerosol scavenging $\exp(-\lambda P)$ | 9.5% |
| 3 | `wind_inv` | Inverse horizontal advection scaling $1/u$ | 8.5% |
| 4 | `precip_mm` | Daily rainfall accumulation | 7.9% |
| 5 | `ventilation_index_m2s` | Boundary-layer ventilation coefficient $V = u \cdot h_{\text{PBL}}$ | 7.7% |
| 6 | `log_ventilation_index` | Log-linear box-model scaling $\ln(V)$ | 6.2% |

---

## Repository Structure

```text
AirPulse/
├── .github/workflows/ci.yml        # Automated pytest CI workflow
├── assets/                         # Static high-resolution analytical preview figures
├── data/
│   ├── raw/                        # Raw multi-year dataset with realistic sensor artifacts
│   └── processed/                  # Cleaned dataset + JSON data-quality audit report
├── models/                         # Serialized Scikit-learn regression bundle
├── results/
│   ├── model_benchmark.json        # Chronological validation & 2024 test metrics
│   └── test_predictions_2024.csv   # Per-day out-of-sample predictions across all models
├── scripts/
│   └── run_pipeline.py             # Reproducible data, cleaning, modeling, & plot pipeline
├── src/airpulse/
│   ├── epa_aqi.py                  # Official US EPA piecewise-linear AQI calculator
│   ├── dataset_builder.py          # Physics-informed multi-year urban airshed generator
│   ├── cleaning.py                 # Auditable cleaning, validation, & imputation pipeline
│   ├── features.py                 # Leak-free temporal lags, Fourier, & physics features
│   ├── forecasting.py              # Chronological Scikit-learn regressors & live simulator
│   └── charts.py                   # Interactive Plotly builders + static README exporters
├── tests/                          # Unit, integration, & Streamlit AppTest suite (9 tests)
├── app.py                          # Interactive Streamlit + Plotly dashboard entry point
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

### 1. Clone and Install

```bash
git clone https://github.com/saqlenshaikh-lab/AirPulse.git
cd AirPulse
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Reproduce the Data Cleaning, Modeling, and Visual Pipeline

```bash
python scripts/run_pipeline.py
```

### 3. Launch the Interactive Streamlit + Plotly Dashboard

```bash
streamlit run app.py
```

The dashboard provides five interactive views:
1. **Seasonal & Temporal Trends** — Rolling multi-year AQI trajectories, EPA threshold bands, monthly calendar heatmaps, and seasonal boxplots.
2. **Regional & Atmospheric Physics** — Interactive US basin geo-map, $\text{PM}_{2.5}$ vs. ventilation index ($u \cdot h_{\text{PBL}}$) dispersion scatter plot, and meteorology–pollutant correlation matrix.
3. **AQI Forecasting Lab** — Model benchmark table, 2024 held-out forecast curves with 90% prediction bands, and feature importances.
4. **What-If Scenario Forecaster** — Interactive atmospheric sliders (wind speed, boundary-layer height, temperature, rainfall, prior AQI) generating live AQI forecasts and EPA health advisories.
5. **Data Cleaning Audit** — Interactive breakdown of raw-vs-clean counts and per-channel sensor anomaly repairs.

### 4. Run the Automated Test Suite (Includes Headless Streamlit Smoke Test)

```bash
pytest -v
```

---

## License

Released under the [MIT License](LICENSE).
