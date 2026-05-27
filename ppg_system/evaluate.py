# -*- coding: utf-8 -*-
"""
evaluate.py — Load saved model and run a comprehensive evaluation report
              on the full test split, including per-class metrics and
              a confusion matrix.

Run:
    python evaluate.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from data_loader import load_dataset, split_and_scale
from ml_model import load_model, evaluate_model
from config import DATASET_PATH


def main():
    print("=" * 62)
    print("  PPG System — Model Evaluation")
    print("=" * 62)

    X, y = load_dataset(DATASET_PATH)
    X_train, X_test, y_train, y_test, _ = split_and_scale(X, y, save_scaler=False)

    clf = load_model()
    metrics = evaluate_model(clf, X_test, y_test)

    print(f"\n  Summary:")
    for k, v in metrics.items():
        print(f"    {k.capitalize():12s}: {v:.2f}%")


if __name__ == "__main__":
    main()
