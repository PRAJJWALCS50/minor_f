# minor_f — Smart meter anomaly detection (Isolation Forest)

Pipeline trains on **2019–2020** smart meter data, saves preprocessors + `IsolationForest` + frozen anomaly threshold, scores **2021** with `transform` only, and ships a **Streamlit** dashboard.

## Repository layout

| Path | Role |
|------|------|
| `combine_smart_meter_baseline.py` | Load 2019–2020 CSVs, features, fit IF, save `artifacts/baseline_if_artifacts.joblib`, `meter_rankings.csv`, `scored_features.parquet` |
| `validate_2021.py` | Load 2021 CSVs + saved artifacts, score, save `meter_rankings_2021.csv`, `scored_features_2021.parquet` |
| `app.py` | Streamlit UI (suspicion bars, meter detail, trained heatmap, IF notes) |
| `artifacts/` | `baseline_if_artifacts.joblib` (imputer, scaler, model, `anomaly_threshold`) |
| `bareilly mathura/` | **Raw CSVs are not committed** (too large for GitHub). Add them locally. |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

Place the six raw CSV files under `bareilly mathura/` (or set env `SMART_METER_DATA_DIR` to that folder). Filenames must match what the scripts expect.

## Regenerate outputs

```bash
python combine_smart_meter_baseline.py
python validate_2021.py
streamlit run app.py
```

## Remote

Upstream: [github.com/PRAJJWALCS50/minor_f](https://github.com/PRAJJWALCS50/minor_f)
