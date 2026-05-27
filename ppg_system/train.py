# -*- coding: utf-8 -*-
"""
train.py — Entry point: trains the Random Forest model from PPG_Dataset.csv
           and saves model + scaler artefacts to models/.

Run:
    python train.py
"""

import sys
import os

# Allow imports from sibling modules in this folder
sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_dataset, split_and_scale
from ml_model import train_model, evaluate_model, save_model
from config import DATASET_PATH


def main():
    print("=" * 62)
    print("  PPG System — Training Pipeline")
    print("=" * 62)

    # 1. Load
    X, y = load_dataset(DATASET_PATH)

    # 2. Split + Scale
    X_train, X_test, y_train, y_test, _ = split_and_scale(X, y, save_scaler=True)

    # 3. Train
    clf = train_model(X_train, y_train)

    # 4. Evaluate
    metrics = evaluate_model(clf, X_test, y_test)

    # 5. Save
    save_model(clf)

    print(f"\n✓ Training complete.  Accuracy = {metrics['accuracy']:.2f}%")
    print("  Artefacts saved in: models/")


if __name__ == "__main__":
    main()
