# -*- coding: utf-8 -*-
"""
ml_model.py — Train, evaluate, save and load the Random Forest PPG classifier.
"""

import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, classification_report, confusion_matrix,
)
from config import N_ESTIMATORS, RANDOM_STATE, MODEL_SAVE_PATH, INV_LABEL_MAP


# ─── Training ─────────────────────────────────────────────────────────────────

def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = N_ESTIMATORS,
) -> RandomForestClassifier:
    """Train a Random Forest classifier on the preprocessed training data.

    Args:
        X_train:      Scaled feature matrix (n_samples, n_features).
        y_train:      Integer label vector (0 = Normal, 1 = MI).
        n_estimators: Number of decision trees.

    Returns:
        Fitted RandomForestClassifier.
    """
    print(f"[ML Model] Training Random Forest  (n_estimators={n_estimators}) …")
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=RANDOM_STATE,
        n_jobs=-1,          # use all CPU cores
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)
    print("[ML Model] Training complete.\n")
    return clf


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_model(
    clf: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Evaluate the trained model on the held-out test set.

    Args:
        clf:    Trained classifier.
        X_test: Scaled test features.
        y_test: True test labels.

    Returns:
        Dict with accuracy, precision, recall, f1.
    """
    y_pred = clf.predict(X_test)

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred) * 100, 2),
        "precision": round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
    }

    print("=" * 60)
    print("  MODEL EVALUATION REPORT")
    print("=" * 60)
    print(f"  Accuracy  : {metrics['accuracy']:.2f}%")
    print(f"  Precision : {metrics['precision']:.2f}%")
    print(f"  Recall    : {metrics['recall']:.2f}%")
    print(f"  F1-Score  : {metrics['f1']:.2f}%")
    print()
    print(classification_report(
        y_test, y_pred,
        target_names=["Normal", "MI"],
    ))
    cm = confusion_matrix(y_test, y_pred)
    print(f"  Confusion Matrix:\n{cm}\n")

    return metrics


# ─── Persistence ──────────────────────────────────────────────────────────────

def save_model(clf: RandomForestClassifier, path: str = MODEL_SAVE_PATH) -> None:
    """Persist the trained model to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(clf, path)
    print(f"[ML Model] Model saved → {path}")


def load_model(path: str = MODEL_SAVE_PATH) -> RandomForestClassifier:
    """Load a previously saved model from disk."""
    clf = joblib.load(path)
    # Single-sample inference does not benefit from parallel workers and some
    # environments block the worker pool that sklearn/joblib try to create.
    if hasattr(clf, "n_jobs"):
        clf.n_jobs = 1
    print(f"[ML Model] Model loaded from: {path}")
    return clf


# ─── Single-sample prediction ─────────────────────────────────────────────────

def predict_sample(
    clf: RandomForestClassifier,
    X_scaled: np.ndarray,
) -> dict:
    """Predict on a single pre-scaled sample.

    Args:
        clf:      Trained classifier.
        X_scaled: 2-D array of shape (1, n_features), already scaled.

    Returns:
        Dict with keys:
            label     (str)   — "Normal" or "MI (Cardiovascular Risk)"
            label_int (int)   — 0 or 1
            proba     (dict)  — probability for each class
    """
    y_pred = int(clf.predict(X_scaled)[0])
    proba = clf.predict_proba(X_scaled)[0]

    return {
        "label":     INV_LABEL_MAP[y_pred],
        "label_int": y_pred,
        "proba": {
            "Normal": round(float(proba[0]) * 100, 1),
            "MI":     round(float(proba[1]) * 100, 1),
        },
    }
