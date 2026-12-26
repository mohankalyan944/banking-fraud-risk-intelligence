import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATASET = Path("data/synthetic_transactions_20.csv")
LABEL = "is_fraud"


def main():
    frame = pd.read_csv(DATASET)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.sort_values("timestamp")

    numeric = [
        "amount",
        "old_balance",
        "new_balance",
        "destination_old_balance",
        "destination_new_balance",
    ]
    categorical = ["currency", "transaction_type", "merchant_category", "channel"]

    frame["hour"] = frame["timestamp"].dt.hour
    frame["balance_delta"] = frame["old_balance"] - frame["new_balance"]
    frame["destination_delta"] = frame["destination_new_balance"] - frame["destination_old_balance"]
    numeric += ["hour", "balance_delta", "destination_delta"]

    features = numeric + categorical
    split = int(len(frame) * 0.75)
    train = frame.iloc[:split]
    test = frame.iloc[split:]

    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    model = Pipeline([
        ("preprocess", preprocessing),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    model.fit(train[features], train[LABEL])
    predictions = model.predict(test[features])
    labels = test[LABEL]

    print(json.dumps({
        "rows": len(frame),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_positive": int(train[LABEL].sum()),
        "test_positive": int(labels.sum()),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "test_transaction_ids": test["transaction_id"].tolist(),
        "limitations": [
            "Only 20 rows; metrics are highly unstable.",
            "Time-based holdout is small and may not represent future data.",
            "Synthetic/hand-crafted patterns may inflate apparent performance.",
            "Customer_token and transaction_id are excluded to avoid identifier leakage.",
            "No claim of real-world performance.",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
