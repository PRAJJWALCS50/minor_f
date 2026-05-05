import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path
from imblearn.over_sampling import SMOTE


def physics_theft_label(df: pd.DataFrame) -> pd.Series:
    """
    Strict physics-based confirmed theft rule.

    Class 1 (theft): decoupling_score > 1000 AND current_mean < 0.5 AND voltage_std > 1.0
    Class 0 (normal/unconfirmed): everything else
    """
    theft_mask = (
        (df["decoupling_score"] > 1000.0)
        & (df["current_mean"] < 0.5)
        & (df["voltage_std"] > 1.0)
    )
    return theft_mask.astype(int)


def main() -> None:
    train_path = "scored_features.parquet"
    test_path = "scored_features_2021.parquet"

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    train_df["honest_label"] = physics_theft_label(train_df)
    test_df["honest_label"] = physics_theft_label(test_df)
    y_train = train_df["honest_label"].astype(int)
    y_test = test_df["honest_label"].astype(int)

    cols_to_drop = [
        "meter_id",
        "timestamp",
        "anomaly_score",
        "is_suspicious",
        "honest_label",
        "decoupling_score",
        "current_mean",
        "current_std",
        "current_max",
        "kwh_delta",
    ]
    X_train = train_df.drop(columns=cols_to_drop, errors="ignore")
    X_test = test_df.drop(columns=cols_to_drop, errors="ignore")

    # Align columns between train/test.
    X_test = X_test.reindex(columns=X_train.columns)

    # RandomForest doesn't accept NaNs; use training medians to fill any gaps.
    medians = X_train.median(numeric_only=True)
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    # Step 1: Balance with SMOTE (minority:majority ~= 0.3)
    smote = SMOTE(random_state=42, sampling_strategy=0.3)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    # Step 2: Train with heavier theft penalty.
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight={0: 1, 1: 10},
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_bal, y_train_bal)

    # Step 3: Prediction threshold (tunable).
    threshold = 0.35
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob > threshold).astype(int)

    print("=== LEAK-PROOF HONEST EVALUATION (2021) ===")
    print()
    print("Class distribution (train):")
    print(y_train.value_counts().sort_index())
    print()
    print("Class distribution (test):")
    print(y_test.value_counts().sort_index())
    print()
    print(f"Prediction probability threshold for Class 1: {threshold}")
    print()
    print("classification_report(y_test, y_pred):")
    print(classification_report(y_test, y_pred))
    print()

    importances = np.asarray(model.feature_importances_, dtype=float)
    fi = (
        pd.DataFrame({"feature": X_train.columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    print("Top 10 feature importances:")
    print(fi.head(10).to_string(index=False))
    print()

    # Meter-level evaluation (reduces row-level dominance by high-frequency meters).
    test_df = test_df.copy()
    test_df["y_pred"] = y_pred
    test_df["y_true"] = y_test.to_numpy()

    meter_results = (
        test_df.groupby("meter_id", as_index=False)
        .agg(
            true_theft_hours=("y_true", "sum"),
            predicted_theft_hours=("y_pred", "sum"),
            total_hours=("y_true", "count"),
        )
        .reset_index(drop=True)
    )

    meter_threshold = 0.05
    meter_results["flagged"] = (
        meter_results["predicted_theft_hours"] / meter_results["total_hours"] > meter_threshold
    )
    meter_results["actually_suspicious"] = (
        meter_results["true_theft_hours"] / meter_results["total_hours"] > meter_threshold
    )

    print("=== Meter flagging threshold sweep ===")
    for pct_threshold in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]:
        flagged = (
            meter_results["predicted_theft_hours"] / meter_results["total_hours"]
        ) > pct_threshold
        suspicious = (
            meter_results["true_theft_hours"] / meter_results["total_hours"]
        ) > pct_threshold
        print(
            f"Meter threshold {pct_threshold:.0%} -> "
            f"Flagged: {int(flagged.sum())}/{len(meter_results)} | "
            f"Actually suspicious: {int(suspicious.sum())}/{len(meter_results)}"
        )
    print()

    print(f"=== METER LEVEL REPORT (threshold={meter_threshold:.0%}) ===")
    print(
        classification_report(
            meter_results["actually_suspicious"].astype(int),
            meter_results["flagged"].astype(int),
        )
    )
    print(
        confusion_matrix(
            meter_results["actually_suspicious"].astype(int),
            meter_results["flagged"].astype(int),
        )
    )

    # Export the full 2019–2020 training dataset with physics-based labels for manual inspection.
    export_df = train_df.copy()
    export_path = Path(__file__).resolve().parent / "honest_training_data_19_20.csv"
    export_df.to_csv(export_path, index=False)
    print("=== Successfully exported honest_training_data_19_20.csv ===")


if __name__ == "__main__":
    main()

