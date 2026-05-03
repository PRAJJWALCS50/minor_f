"""
Validate the trained anomaly-detection pipeline on unseen 2021 data.

Loads the four artifacts saved by ``combine_smart_meter_baseline.py``
(SimpleImputer, StandardScaler, IsolationForest, anomaly_threshold), runs the
two 2021 raw CSVs through the exact same feature pipeline, applies
``transform`` (NOT ``fit_transform``), scores with the saved Isolation Forest,
and reports normal vs. suspicious counts plus the suspicious percentage.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from combine_smart_meter_baseline import (
    ML_FEATURE_COLUMNS,
    _infer_city,
    _standardize_columns,
    add_decoupling_and_time_features,
    apply_schema_datetime_year_filter,
    extract_hourly_features,
    prepare_ml_matrix,
    sort_and_set_timestamp_index,
)


VALIDATION_YEAR = 2021
EXPECTED_2021_FILES = (
    "CEEW - Smart meter data Bareilly 2021.csv",
    "SM Cleaned Data MH2021.csv",
)


def load_2021_dataframe(data_dir: Path) -> pd.DataFrame:
    """Load only the two 2021 raw CSVs and standardize their column names."""
    pieces: list[pd.DataFrame] = []
    for filename in EXPECTED_2021_FILES:
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required 2021 CSV not found: {path}")

        df = pd.read_csv(path)
        std = _standardize_columns(df)

        if "city" not in std.columns or std["city"].isna().all():
            std["city"] = _infer_city(str(path))

        pieces.append(std)

    out = pd.concat(pieces, ignore_index=True)
    out = out.dropna(how="all")
    return out


def main() -> None:
    default_dir = Path(__file__).resolve().parent / "bareilly mathura"
    data_dir = Path(os.environ.get("SMART_METER_DATA_DIR", default_dir))
    if not data_dir.is_dir():
        print(f"Data directory not found: {data_dir}", file=sys.stderr)
        sys.exit(1)

    artifacts_path = (
        Path(__file__).resolve().parent / "artifacts" / "baseline_if_artifacts.joblib"
    )
    if not artifacts_path.is_file():
        print(
            f"Trained artifacts not found at {artifacts_path}.\n"
            "Run combine_smart_meter_baseline.py first to fit and save them.",
            file=sys.stderr,
        )
        sys.exit(1)

    artifacts = joblib.load(artifacts_path)
    imputer = artifacts["imputer"]
    scaler = artifacts["scaler"]
    model = artifacts["model"]
    anomaly_threshold = float(artifacts["anomaly_threshold"])
    print(f"=== Loaded trained artifacts: {artifacts_path} ===")
    print(f"anomaly_threshold (frozen from training): {anomaly_threshold:.6f}")
    print()

    df_raw = load_2021_dataframe(data_dir)
    print(f"=== Loaded raw 2021 rows: {len(df_raw):,} ===")
    print("=== columns (after standardization) ===")
    print(df_raw.columns.tolist())
    print()

    df = apply_schema_datetime_year_filter(df_raw, {VALIDATION_YEAR})
    print(f"=== Rows after year filter (== {VALIDATION_YEAR}): {len(df):,} ===")
    print("=== timestamp year distribution (sanity check) ===")
    print(df["timestamp"].dt.year.value_counts().sort_index())
    print()

    if df.empty:
        print(
            "No 2021 rows survived the schema/year filter; aborting.",
            file=sys.stderr,
        )
        sys.exit(1)

    df = sort_and_set_timestamp_index(df)
    df_features = extract_hourly_features(df)
    df_features = add_decoupling_and_time_features(df_features)
    print(f"=== Hourly windows extracted from 2021 data: {len(df_features):,} ===")
    print()

    X_2021 = prepare_ml_matrix(df_features)
    X_2021_imputed = imputer.transform(X_2021)
    X_2021_scaled = np.asarray(
        scaler.transform(X_2021_imputed),
        dtype=np.float64,
    )
    print(f"=== X_2021_scaled.shape (rows, ML features): {X_2021_scaled.shape} ===")
    print(f"(ML feature order: {ML_FEATURE_COLUMNS})")
    print()

    df_features["anomaly_score"] = model.decision_function(X_2021_scaled)
    df_features["is_suspicious"] = df_features["anomaly_score"] < anomaly_threshold

    counts = df_features["is_suspicious"].value_counts()
    n_total = int(len(df_features))
    n_suspicious = int(counts.get(True, 0))
    n_normal = int(counts.get(False, 0))
    pct_suspicious = (n_suspicious / n_total * 100.0) if n_total else 0.0
    pct_normal = (n_normal / n_total * 100.0) if n_total else 0.0

    print("=" * 72)
    print(f"  2021 Validation Summary (threshold = {anomaly_threshold:.6f})")
    print("=" * 72)
    print(f"  Total 2021 hourly windows : {n_total:,}")
    print(f"  Normal     (False)        : {n_normal:,}  ({pct_normal:6.2f}%)")
    print(f"  Suspicious (True)         : {n_suspicious:,}  ({pct_suspicious:6.2f}%)")
    print("=" * 72)
    print()
    print(f"Percentage of 2021 windows flagged suspicious: {pct_suspicious:.2f}%")
    print()
    print("=== anomaly_score describe (2021) ===")
    print(df_features["anomaly_score"].describe())

    df_meter_ranking_2021 = (
        df_features.groupby("meter_id", as_index=False)
        .agg(
            total_hours=("meter_id", "size"),
            flagged_hours=("is_suspicious", "sum"),
            mean_anomaly_score=("anomaly_score", "mean"),
            max_decoupling=("decoupling_score", "max"),
        )
    )
    df_meter_ranking_2021["flagged_hours"] = df_meter_ranking_2021["flagged_hours"].astype(int)
    df_meter_ranking_2021["suspicion_ratio"] = (
        df_meter_ranking_2021["flagged_hours"] / df_meter_ranking_2021["total_hours"] * 100.0
    )
    df_meter_ranking_2021 = df_meter_ranking_2021.sort_values(
        "mean_anomaly_score", ascending=True
    ).reset_index(drop=True)

    project_root = Path(__file__).resolve().parent
    rankings_path = project_root / "meter_rankings_2021.csv"
    scored_path = project_root / "scored_features_2021.parquet"
    df_meter_ranking_2021.to_csv(rankings_path, index=False)
    try:
        df_features.to_parquet(scored_path, index=False)
        scored_msg = f"Saved 2021 scored features: {scored_path}"
    except (ImportError, ValueError) as exc:
        fallback = scored_path.with_suffix(".csv")
        df_features.to_csv(fallback, index=False)
        scored_msg = (
            f"Parquet engine unavailable ({exc}); saved CSV fallback: {fallback}"
        )

    print()
    print("=" * 72)
    print("  2021 outputs saved successfully")
    print("=" * 72)
    print(f"  meter rankings  -> {rankings_path}")
    print(f"  scored features -> {scored_msg}")
    print("=" * 72)


if __name__ == "__main__":
    main()
