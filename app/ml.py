import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "baseline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


def _synthetic_data(seed: int = 42):
    rng = np.random.default_rng(seed)
    normal = rng.normal(0, 1, (900, 3))
    fraud = rng.normal([2.2, 1.7, 1.2], [1.0, 1.0, 1.0], (100, 3))
    X = np.vstack([normal, fraud])
    y = np.array([0] * 900 + [1] * 100)
    order = rng.permutation(len(y))
    return X[order], y[order]


def train_model():
    MODEL_DIR.mkdir(exist_ok=True)
    X, y = _synthetic_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", random_state=42, solver="liblinear"))
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    pr_auc = float(np.trapezoid(precision, recall))
    metrics = {
        "model_version": "baseline-logistic-v1",
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "pr_auc": pr_auc,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "dataset": "Synthetic demo data; not representative of real fraud prevalence.",
        "limitations": "Demonstration only. Signals are proxy features and scores are not proof of fraud.",
    }
    isolation = IsolationForest(random_state=42, contamination="auto").fit(X_train)
    joblib.dump({"baseline": model, "isolation_forest": isolation}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics), encoding="utf-8")
    return model, metrics


def load_or_train():
    if MODEL_PATH.exists() and METRICS_PATH.exists():
        return joblib.load(MODEL_PATH)["baseline"], json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return train_model()


def features(amount: float, merchant_category: str, channel: str):
    unusual_categories = {"crypto", "gambling", "wire"}
    unusual_channels = {"international", "web"}
    amount_signal = min(np.log1p(max(amount, 0)) / 10.0, 3.0)
    category_signal = 2.0 if merchant_category.lower() in unusual_categories else 0.0
    channel_signal = 1.5 if channel.lower() in unusual_channels else 0.0
    return np.array([[amount_signal, category_signal, channel_signal]])


def assess(model, amount, merchant_category, channel):
    score = float(model.predict_proba(features(amount, merchant_category, channel))[0, 1])
    reasons = []
    if amount >= 10000:
        reasons.append("UNUSUAL_AMOUNT")
    if merchant_category.lower() in {"crypto", "gambling", "wire"}:
        reasons.append("HIGH_RISK_CATEGORY")
    if channel.lower() in {"international", "web"}:
        reasons.append("UNUSUAL_CHANNEL")
    if not reasons:
        reasons.append("BASELINE_MODEL_SIGNALS")
    return score, reasons
