# -*- coding: utf-8 -*-
"""
data_loader.py — Dataset loading, preprocessing, and train-test split
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

from config import (
    DATASET_PATH, LABEL_COLUMN, LABEL_MAP,
    TEST_SIZE, RANDOM_STATE, SCALER_SAVE_PATH
)


def load_dataset(path: str = DATASET_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Load PPG_Dataset.csv and return (X, y) arrays.

    Args:
        path: Path to the CSV file.

    Returns:
        X: Feature matrix (n_samples, n_features).
        y: Integer label vector (0 = Normal, 1 = MI).
    """
    print(f"[DataLoader] Loading dataset from: {path}")
    df = pd.read_csv(path)
    print(f"[DataLoader] Shape: {df.shape}  |  Label distribution:\n{df[LABEL_COLUMN].value_counts().to_string()}\n")

    y_raw = df[LABEL_COLUMN].values
    X = df.drop(columns=[LABEL_COLUMN]).values.astype(np.float32)

    # Map string labels → integers
    y = np.array([LABEL_MAP[lbl] for lbl in y_raw], dtype=np.int32)
    return X, y


def split_and_scale(
    X: np.ndarray,
    y: np.ndarray,
    save_scaler: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Perform train-test split and StandardScaler normalisation.

    Args:
        X: Raw feature matrix.
        y: Label vector.
        save_scaler: If True, persist the fitted scaler to disk.

    Returns:
        X_train, X_test, y_train, y_test, scaler
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    if save_scaler:
        os.makedirs(os.path.dirname(SCALER_SAVE_PATH), exist_ok=True)
        joblib.dump(scaler, SCALER_SAVE_PATH)
        print(f"[DataLoader] Scaler saved → {SCALER_SAVE_PATH}")

    print(
        f"[DataLoader] Train: {X_train.shape} | Test: {X_test.shape}\n"
        f"             Train labels — 0:{(y_train==0).sum()} 1:{(y_train==1).sum()}\n"
        f"             Test  labels — 0:{(y_test==0).sum()} 1:{(y_test==1).sum()}\n"
    )
    return X_train, X_test, y_train, y_test, scaler


def load_scaler(path: str = SCALER_SAVE_PATH) -> StandardScaler:
    """Load a previously saved scaler from disk."""
    scaler = joblib.load(path)
    print(f"[DataLoader] Scaler loaded from: {path}")
    return scaler


def preprocess_single_sample(
    signal: list | np.ndarray,
    scaler: StandardScaler
) -> np.ndarray:
    """Preprocess a single raw PPG signal for inference.

    Args:
        signal: 1-D array/list of raw PPG amplitude values (length = n_features).
        scaler: Fitted StandardScaler.

    Returns:
        Scaled 2-D array of shape (1, n_features) ready for model.predict().
    """
    arr = np.array(signal, dtype=np.float32).reshape(1, -1)
    scaled = scaler.transform(arr)
    return scaled
