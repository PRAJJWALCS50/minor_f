import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


def main() -> None:
    train_path = "scored_features.parquet"
    test_path = "scored_features_2021.parquet"

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    # Establish the label (pseudo-labeling) using training-only threshold.
    threshold = float(train_df["anomaly_score"].quantile(0.30))
    y_train = (train_df["anomaly_score"] < threshold).astype(int)
    y_test = (test_df["anomaly_score"] < threshold).astype(int)

    # Establish the features.
    drop_cols = ["meter_id", "timestamp", "anomaly_score", "is_suspicious"]
    X_train = train_df.drop(columns=drop_cols, errors="ignore")
    X_test = test_df.drop(columns=drop_cols, errors="ignore")

    # Ensure test has same columns/order as train.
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

    print("=== Step 8: Supervised 2021 Evaluation ===")
    print(f"Training quantile used for pseudo-label threshold: 0.30")
    print(f"Threshold (train_df['anomaly_score'].quantile(0.30)): {threshold}")
    print()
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

