"""
Load smart meter CSVs for 2019–2020 only, combine, add city, standardize columns.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        pd.Index(df.columns)
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )
    return df


def _infer_city(csv_path: str) -> str:
    name = os.path.basename(csv_path)
    nlow = name.lower()
    if "bareilly" in nlow:
        return "Bareilly"
    if "mathura" in nlow:
        return "Mathura"
    # SM Cleaned Data BR2019.csv — BR = Bareilly
    if re.search(r"(?i)\bbr\d{4}", name):
        return "Bareilly"
    # SM Cleaned Data MH2021.csv — MH = Mathura (excluded by year filter if 2021)
    if re.search(r"(?i)\bmh\d{4}", name):
        return "Mathura"
    raise ValueError(f"Could not infer city from filename: {name!r}")


def _include_for_baseline_year(filename: str) -> bool:
    """Use only 2019 and 2020 files; ignore 2021 entirely."""
    base = os.path.basename(filename)
    if "2021" in base:
        return False
    return "2019" in base or "2020" in base


def load_baseline_dataframe(data_dir: Path) -> pd.DataFrame:
    csv_paths = sorted(data_dir.glob("*.csv"))
    selected = [p for p in csv_paths if _include_for_baseline_year(p.name)]
    if not selected:
        raise FileNotFoundError(
            f"No 2019/2020 CSV files found under {data_dir.resolve()}"
        )

    pieces: list[pd.DataFrame] = []
    for path in selected:
        df = pd.read_csv(path)
        std = _standardize_columns(df)

        city_col = "city"
        has_city = city_col in std.columns and std[city_col].notna().any()
        if not has_city:
            std[city_col] = _infer_city(str(path))

        pieces.append(std)

    out = pd.concat(pieces, ignore_index=True)
    out = out.dropna(how="all")
    return out


# After `_standardize_columns`, raw CEEW/cleaned CSVs use these names.
_STANDARD_TO_CANONICAL = {
    "x_timestamp": "timestamp",
    "meter": "meter_id",
    "t_kwh": "kwh",
    "z_avg_voltage_(volt)": "voltage",
    "z_avg_current_(amp)": "current",
    "y_freq_(hz)": "frequency",
    "city": "city",
}

_CANONICAL_ORDER = [
    "timestamp",
    "meter_id",
    "kwh",
    "voltage",
    "current",
    "frequency",
    "city",
]


def apply_schema_datetime_year_filter(
    df: pd.DataFrame, years: set[int] | list[int]
) -> pd.DataFrame:
    """Rename to canonical schema, parse timestamps, keep rows whose year is in ``years``."""
    years = set(years)
    cols = [str(c) for c in df.columns]
    required_sources = list(_STANDARD_TO_CANONICAL.keys())
    missing = [c for c in required_sources if c not in cols]
    if missing:
        raise ValueError(
            "Expected standardized column names missing for rename. "
            f"Missing: {missing!r}. Current columns: {cols!r}"
        )
    extra = [c for c in cols if c not in required_sources]
    if extra:
        raise ValueError(
            "Unexpected columns after standardization (cannot map to schema). "
            f"Extra: {extra!r}. Expected exactly: {required_sources!r}"
        )

    out = df[required_sources].rename(columns=_STANDARD_TO_CANONICAL)
    out = out[_CANONICAL_ORDER]
    out = out.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out[out["timestamp"].dt.year.isin(years)]
    return out


def apply_schema_datetime_and_year_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Rename to canonical schema, parse timestamps, keep only 2019–2020 rows."""
    return apply_schema_datetime_year_filter(df, {2019, 2020})


def sort_and_set_timestamp_index(df: pd.DataFrame) -> pd.DataFrame:
    """Order by meter then time; use timestamp as the index for windowing."""
    out = df.sort_values(by=["meter_id", "timestamp"], kind="mergesort")
    return out.set_index("timestamp")


def inject_synthetic_theft(df_raw: pd.DataFrame, target_meter_id: str) -> pd.DataFrame:
    """
    Copy 3-minute ``df_raw`` rows for ``target_meter_id`` only, then simulate a
    meter bypass on **2020-07-15** from **18:00** up to (but not including) **22:00**:
    ``current`` flat at 0.01, ``kwh`` frozen to the **17:57:00** reading when that
    index exists, otherwise the nearest 3-minute stamp on that day before 18:00;
    ``voltage`` is left unchanged.

    Expects ``df_raw`` with a :class:`pandas.DatetimeIndex` of timestamps and a
    ``meter_id`` column (as produced by ``sort_and_set_timestamp_index``).
    """
    if not isinstance(df_raw.index, pd.DatetimeIndex):
        raise TypeError("df_raw must use a DatetimeIndex of timestamps as its index.")
    if "meter_id" not in df_raw.columns or "kwh" not in df_raw.columns or "current" not in df_raw.columns:
        raise ValueError("df_raw must contain columns: meter_id, kwh, current (and typically voltage).")

    out = df_raw.loc[df_raw["meter_id"] == target_meter_id].copy()

    window_start = pd.Timestamp("2020-07-15 18:00:00")
    window_end = pd.Timestamp("2020-07-15 22:00:00")
    anchor_ts = pd.Timestamp("2020-07-15 17:57:00")

    day_lo = pd.Timestamp("2020-07-15 00:00:00")
    pre_window = out.loc[(out.index >= day_lo) & (out.index < window_start)]
    if pre_window.empty:
        raise ValueError(
            f"No rows on 2020-07-15 before 18:00 for meter_id={target_meter_id!r}; "
            "cannot anchor kwh flatline."
        )
    if anchor_ts in out.index:
        kwh_anchor = out.loc[anchor_ts, "kwh"]
    else:
        # Same calendar day, nearest timestamp to 17:57 (3-minute grid gaps).
        pos = int(pre_window.index.get_indexer([anchor_ts], method="nearest")[0])
        kwh_anchor = pre_window.iloc[pos]["kwh"]
    if isinstance(kwh_anchor, pd.Series):
        kwh_anchor = kwh_anchor.iloc[0]
    kwh_flat = float(kwh_anchor)

    window_mask = (out.index >= window_start) & (out.index < window_end)
    out.loc[window_mask, "current"] = 0.01
    out.loc[window_mask, "kwh"] = kwh_flat
    return out


def _flatten_agg_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out


def extract_hourly_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per ``meter_id``, 1-hour resample on the DatetimeIndex with aggregated
    features. Std NaNs (single-point windows) are set to 0; rows with no
    readings in the hour are dropped so aggregates are complete.
    """
    g = df.groupby("meter_id").resample("1h")
    df_features = g.agg(
        voltage_mean=("voltage", "mean"),
        voltage_std=("voltage", "std"),
        voltage_min=("voltage", "min"),
        voltage_max=("voltage", "max"),
        current_mean=("current", "mean"),
        current_std=("current", "std"),
        current_max=("current", "max"),
        frequency_mean=("frequency", "mean"),
        frequency_std=("frequency", "std"),
        kwh_delta=("kwh", lambda s: float(s.max() - s.min())),
    )
    df_features = _flatten_agg_columns(df_features)

    std_cols = [c for c in df_features.columns if c.endswith("_std")]
    df_features[std_cols] = df_features[std_cols].fillna(0)
    df_features = df_features.dropna(how="any")
    return df_features


def add_decoupling_and_time_features(df_features: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized decoupling score, flat ``meter_id`` / ``timestamp`` columns,
    and calendar features for ML.
    """
    out = df_features.copy()
    out["decoupling_score"] = out["voltage_std"] / (out["current_std"] + 0.001)
    out = out.reset_index()
    ts = out["timestamp"]
    out["hour"] = ts.dt.hour
    out["is_weekend"] = ts.dt.dayofweek.isin([5, 6])
    out["is_evening"] = ts.dt.hour.between(18, 22, inclusive="both")
    return out


# Ten hourly aggregates + decoupling + calendar (exclude meter_id, timestamp).
ML_FEATURE_COLUMNS = [
    "voltage_mean",
    "voltage_std",
    "voltage_min",
    "voltage_max",
    "current_mean",
    "current_std",
    "current_max",
    "frequency_mean",
    "frequency_std",
    "kwh_delta",
    "decoupling_score",
    "hour",
    "is_weekend",
    "is_evening",
]


def prepare_ml_matrix(df_features: pd.DataFrame) -> np.ndarray:
    """
    Build the ML design matrix: ``ML_FEATURE_COLUMNS`` order, ``+/-`` ``inf``
    replaced with NaN, values as ``float64`` for sklearn.
    """
    missing = [c for c in ML_FEATURE_COLUMNS if c not in df_features.columns]
    if missing:
        raise ValueError(f"df_features missing ML columns: {missing!r}")

    X = df_features[ML_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return np.asarray(X.astype(np.float64), dtype=np.float64)


def find_elbow_threshold(scores_series: pd.Series) -> float:
    """
    Data-driven threshold via elbow method on the sorted score curve.

    Steps:
    - drop NaNs, sort ascending, convert to numpy
    - normalize x (indices) and y (scores) each to [0, 1]
    - compute perpendicular distance to the (0,0)->(1,1) line:
      |x - y| / sqrt(2)
    - return the original (un-normalized) score at maximum distance
    """
    s = scores_series.dropna().sort_values(kind="mergesort")
    scores = np.asarray(s.to_numpy(), dtype=np.float64)
    if scores.size == 0:
        raise ValueError("Cannot compute elbow threshold: no non-NaN scores provided.")
    if scores.size == 1:
        return float(scores[0])

    n = scores.size
    x_coords = np.linspace(0.0, 1.0, n, dtype=np.float64)

    y_min = float(scores.min())
    y_max = float(scores.max())
    y_range = y_max - y_min
    if y_range == 0.0:
        y_coords = np.zeros(n, dtype=np.float64)
    else:
        y_coords = (scores - y_min) / y_range

    distances = np.abs(x_coords - y_coords) / np.sqrt(2.0)
    elbow_idx = int(np.argmax(distances))
    return float(scores[elbow_idx])


def main() -> None:
    default_dir = Path(__file__).resolve().parent / "bareilly mathura"
    data_dir = Path(os.environ.get("SMART_METER_DATA_DIR", default_dir))
    if not data_dir.is_dir():
        print(f"Data directory not found: {data_dir}", file=sys.stderr)
        sys.exit(1)

    df = load_baseline_dataframe(data_dir)
    df = apply_schema_datetime_and_year_filter(df)

    print("=== columns (after rename) ===")
    print(df.columns.tolist())
    print()
    print("=== timestamp year distribution ===")
    print(df["timestamp"].dt.year.value_counts().sort_index())
    print()

    df = sort_and_set_timestamp_index(df)

    print("=== df.info() ===")
    df.info()
    print()
    print("=== df.head(10) (index = timestamp; sorted by meter_id, time) ===")
    print(df.head(10))

    df_features = extract_hourly_features(df)
    df_features = add_decoupling_and_time_features(df_features)
    print()
    print("=== df_features.head() (final feature set) ===")
    print(df_features.head())
    print()
    print("=== df_features.columns (final) ===")
    print(df_features.columns.tolist())

    # Step 3: fit preprocessors and Isolation Forest (retain objects for synthetic test).
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_matrix = prepare_ml_matrix(df_features)
    X_imputed = imputer.fit_transform(X_matrix)
    X_scaled = np.asarray(scaler.fit_transform(X_imputed), dtype=np.float64)
    print()
    print("=== X_scaled.shape (rows, ML features) ===")
    print(X_scaled.shape)

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)
    df_features["anomaly_score"] = model.decision_function(X_scaled)
    anomaly_threshold = find_elbow_threshold(df_features["anomaly_score"])
    print()
    print(f"=== Elbow threshold (computed) === {anomaly_threshold}")
    df_features["is_suspicious"] = df_features["anomaly_score"] < anomaly_threshold

    artifacts_dir = Path(__file__).resolve().parent / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifacts_dir / "baseline_if_artifacts.joblib"
    joblib.dump(
        {
            "imputer": imputer,
            "scaler": scaler,
            "model": model,
            "anomaly_threshold": anomaly_threshold,
        },
        artifact_path,
    )
    print()
    print(f"=== Saved trained artifacts: {artifact_path} ===")

    print()
    print("=== Step 4: Anomaly Threshold ===")
    print(f"Elbow-derived threshold (saved as anomaly_threshold): {anomaly_threshold}")
    print()
    n_total = int(len(df_features))
    n_suspicious = int(df_features["is_suspicious"].sum())
    n_normal = n_total - n_suspicious
    pct_below = (n_suspicious / n_total * 100.0) if n_total else 0.0
    print(f"Total windows: {n_total} | normal: {n_normal} | suspicious: {n_suspicious}")
    print(f"Percent below natural elbow threshold: {pct_below:.6f}%")

    sanity_check_cols = [
        "decoupling_score",
        "voltage_std",
        "current_std",
        "voltage_mean",
        "current_mean",
        "anomaly_score",
    ]
    feature_comparison = (
        df_features.groupby("is_suspicious")[sanity_check_cols].mean().reindex([False, True])
    )
    print()
    print("=" * 72)
    print("  Step 4.2: Feature comparison sanity check (mean by is_suspicious)")
    print("=" * 72)
    print("  False = normal windows   |   True = suspicious (anomaly_score < elbow-derived threshold)")
    print()

    normal_mean = feature_comparison.loc[False]
    suspicious_mean = feature_comparison.loc[True]
    w_metric = max(len(c) for c in sanity_check_cols)
    w_num = 16
    header = (
        f"  {'metric'.ljust(w_metric)} | "
        f"{'normal mean'.rjust(w_num)} | "
        f"{'suspicious mean'.rjust(w_num)} | "
        f"{'delta (susp-norm)'.rjust(w_num)}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for col in sanity_check_cols:
        n_m = float(normal_mean[col])
        s_m = float(suspicious_mean[col])
        dlt = s_m - n_m
        print(
            f"  {col.ljust(w_metric)} | "
            f"{n_m:>{w_num}.6f} | "
            f"{s_m:>{w_num}.6f} | "
            f"{dlt:>{w_num}.6f}"
        )
    print("=" * 72)

    print()
    print("=== df_features[['meter_id', 'timestamp', 'anomaly_score']].head() ===")
    print(df_features[["meter_id", "timestamp", "anomaly_score"]].head())
    print()
    print("=== df_features['anomaly_score'].describe() ===")
    print(df_features["anomaly_score"].describe())

    df_meter_ranking = (
        df_features.groupby("meter_id", as_index=False)
        .agg(
            total_hours=("meter_id", "size"),
            flagged_hours=("is_suspicious", "sum"),
            mean_anomaly_score=("anomaly_score", "mean"),
            min_anomaly_score=("anomaly_score", "min"),
            max_decoupling=("decoupling_score", "max"),
        )
    )
    df_meter_ranking["flagged_hours"] = df_meter_ranking["flagged_hours"].astype(int)
    df_meter_ranking["suspicion_ratio"] = (
        df_meter_ranking["flagged_hours"] / df_meter_ranking["total_hours"] * 100.0
    )
    df_meter_ranking = df_meter_ranking.sort_values(
        "mean_anomaly_score", ascending=True
    ).reset_index(drop=True)

    print()
    print("=== Step 6: Meter-level suspicion (top 10 by mean_anomaly_score, ascending) ===")
    print(df_meter_ranking.head(10))

    project_root = Path(__file__).resolve().parent
    rankings_path = project_root / "meter_rankings.csv"
    scored_path = project_root / "scored_features.parquet"
    df_meter_ranking.to_csv(rankings_path, index=False)
    try:
        df_features.to_parquet(scored_path, index=False)
        scored_msg = f"Saved baseline scored features: {scored_path}"
    except (ImportError, ValueError) as exc:
        fallback = scored_path.with_suffix(".csv")
        df_features.to_csv(fallback, index=False)
        scored_msg = (
            f"Parquet engine unavailable ({exc}); saved CSV fallback: {fallback}"
        )
    print()
    print(f"=== Saved baseline meter rankings: {rankings_path} ===")
    print(f"=== {scored_msg} ===")

    # Step 5: synthetic bypass on 3-minute data, then hourly features + frozen IF threshold.
    print()
    print("=== Step 5a: Raw synthetic theft window (3-minute) ===")
    theft_meter = "MH02"
    tampered_raw = inject_synthetic_theft(df, theft_meter)
    ws = pd.Timestamp("2020-07-15 18:00:00")
    we = pd.Timestamp("2020-07-15 22:00:00")
    tamper_window = tampered_raw.loc[(tampered_raw.index >= ws) & (tampered_raw.index < we)]
    print(f"meter_id={theft_meter!r} | window [{ws} .. {we}) | rows={len(tamper_window)}")
    if len(tamper_window) == 0:
        print("(No rows in tamper window for this meter/date; check data coverage.)")
    else:
        print(
            f"current in window: min={tamper_window['current'].min():.6g}, "
            f"max={tamper_window['current'].max():.6g} (expect flat 0.01)"
        )
        print(f"kwh in window: unique values = {tamper_window['kwh'].nunique()} (expect 1)")
        print()
        print(tamper_window[["kwh", "voltage", "current"]])

    tampered_features = add_decoupling_and_time_features(
        extract_hourly_features(tampered_raw)
    )
    X_tamper = prepare_ml_matrix(tampered_features)
    X_tamper_scaled = np.asarray(
        scaler.transform(imputer.transform(X_tamper)),
        dtype=np.float64,
    )
    tampered_features["anomaly_score"] = model.decision_function(X_tamper_scaled)

    tamper_day = pd.Timestamp("2020-07-15").normalize()
    mask_tamper_hours = (
        (tampered_features["timestamp"].dt.normalize() == tamper_day)
        & (tampered_features["timestamp"].dt.hour.isin([18, 19, 20, 21]))
    )
    theft_hourly = tampered_features.loc[mask_tamper_hours].sort_values("timestamp")

    print()
    print("=== Step 5: Synthetic Theft Detection Results ===")
    print(f"Using fixed training threshold anomaly_threshold = {anomaly_threshold:.6f}")
    print("(is_suspicious = anomaly_score < anomaly_threshold)")
    print()
    if theft_hourly.empty:
        print("No hourly rows found for 2020-07-15 hours 18–21 after feature extraction.")
    else:
        out_tbl = theft_hourly.copy()
        out_tbl["hour"] = out_tbl["timestamp"].dt.hour
        out_tbl["is_suspicious"] = out_tbl["anomaly_score"] < anomaly_threshold
        print(out_tbl[["hour", "decoupling_score", "anomaly_score", "is_suspicious"]].to_string())


if __name__ == "__main__":
    main()
