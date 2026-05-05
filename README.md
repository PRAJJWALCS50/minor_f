# minor_f — Smart meter anomaly detection (Isolation Forest)

Pipeline trains on **2019–2020** smart meter data, saves preprocessors + `IsolationForest` + frozen anomaly threshold, scores **2021** with `transform` only, and ships a **Streamlit** dashboard.

## Repository layout

| Path | Role |
|------|------|
| `combine_smart_meter_baseline.py` | Load 2019–2020 CSVs, features, fit IF, compute **elbow-derived** anomaly threshold, save `artifacts/baseline_if_artifacts.joblib`, `meter_rankings.csv`, `scored_features.parquet` |
| `validate_2021.py` | Load 2021 CSVs + saved artifacts, score, save `meter_rankings_2021.csv`, `scored_features_2021.parquet` |
| `train_supervised_2021.py` | Train `RandomForestClassifier` on 2019–2020 pseudo-labels, evaluate on 2021 pseudo-labels (time-machine test) |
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
python train_supervised_2021.py
streamlit run app.py
```

## Anomaly thresholding (Elbow Method)

`combine_smart_meter_baseline.py` derives a **purely data-driven** anomaly threshold from the distribution of `anomaly_score` using the elbow method:

- Drop NaNs, sort scores ascending
- Normalize x (index) and y (score) to \([0,1]\)
- Compute distance to the diagonal line \((0,0)\rightarrow(1,1)\): \(|x-y|/\sqrt{2}\)
- Use the score at the maximum distance as the natural threshold

The computed threshold is printed during the run and saved into `artifacts/baseline_if_artifacts.joblib` as `anomaly_threshold`.

## Step 8: Supervised 2021 evaluation (pseudo-labeling)

`train_supervised_2021.py` loads:

- `scored_features.parquet` (train; from baseline run)
- `scored_features_2021.parquet` (test; from 2021 validation run)

It pseudo-labels both sets using a **training-only** threshold:

- `threshold = train_df['anomaly_score'].quantile(0.0426)`
- `y = (anomaly_score < threshold).astype(int)`

Then it trains a `RandomForestClassifier(class_weight='balanced')`, prints a classification report + confusion matrix, and shows the top 10 feature importances.

## Remote

Upstream: [github.com/PRAJJWALCS50/minor_f](https://github.com/PRAJJWALCS50/minor_f)
