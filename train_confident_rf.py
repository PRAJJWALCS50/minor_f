import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


def apply_confident_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Definite Normal: top 30% safest anomaly_score (higher = less anomalous for IF decision_function).
    safe_cutoff = float(out["anomaly_score"].quantile(0.70))

    # Definite Theft: physics-driven extreme decoupling + low current + non-trivial voltage variation.
    # (Thresholds can be tuned if distribution shifts.)
    theft_mask = (
        (out["decoupling_score"] > 1000.0)
        & (out["current_mean"] < 0.5)
        & (out["voltage_std"] > 1.0)
    )
    normal_mask = out["anomaly_score"] > safe_cutoff

    out["confident_label"] = np.nan
    out.loc[theft_mask, "confident_label"] = 1
    out.loc[normal_mask, "confident_label"] = 0

    return out


def main() -> None:
    train_path = "scored_features.parquet"
    test_path = "scored_features_2021.parquet"

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    train_df = apply_confident_labels(train_df)
    test_df = apply_confident_labels(test_df)

    train_kept = train_df.dropna(subset=["confident_label"]).copy()
    test_kept = test_df.dropna(subset=["confident_label"]).copy()

    n_train_total = int(len(train_df))
    n_test_total = int(len(test_df))
    n_train_kept = int(len(train_kept))
    n_test_kept = int(len(test_kept))

    # Prepare X/y.
    y_train = train_kept["confident_label"].astype(int)
    y_test = test_kept["confident_label"].astype(int)

    drop_cols = ["meter_id", "timestamp", "anomaly_score", "is_suspicious", "confident_label"]
    X_train = train_kept.drop(columns=drop_cols, errors="ignore")
    X_test = test_kept.drop(columns=drop_cols, errors="ignore")

    # Align columns between train/test.
    X_test = X_test.reindex(columns=X_train.columns)

    # RandomForest doesn't accept NaNs; use training medians to fill any gaps.
    medians = X_train.median(numeric_only=True)
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("=== Confident Learning Evaluation (Physics-Based) ===")
    print()
    print("Rows dropped vs kept (uncertain middle is dropped):")
    print(
        f"Train: total={n_train_total} | kept={n_train_kept} | dropped={n_train_total - n_train_kept}"
    )
    print(
        f"Test : total={n_test_total} | kept={n_test_kept} | dropped={n_test_total - n_test_kept}"
    )
    print()
    print("Train label counts (kept only):")
    print(y_train.value_counts().sort_index())
    print()
    print("Test label counts (kept only):")
    print(y_test.value_counts().sort_index())
    print()
    print("classification_report(y_test, y_pred):")
    print(classification_report(y_test, y_pred))
    print("confusion_matrix(y_test, y_pred):")
    print(confusion_matrix(y_test, y_pred))
    print()

    importances = np.asarray(model.feature_importances_, dtype=float)
    fi = (
        pd.DataFrame({"feature": X_train.columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    print("Top 10 feature importances:")
    print(fi.head(10).to_string(index=False))


if __name__ == "__main__":
    main()

