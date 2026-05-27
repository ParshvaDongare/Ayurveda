# -*- coding: utf-8 -*-
"""
predict.py — Inference demo: run the full pipeline on a sample drawn from
             the dataset (or supply your own sensor reading).

Usage examples
--------------
  # Use a random sample from the dataset (default):
  python predict.py

  # Use a specific row index:
  python predict.py --row 42

  # Pass a CSV file of a single row (no header, 2000 values):
  python predict.py --file my_reading.csv

  # Use the live-sensor API function directly from code:
      from predict import live_predict
      result = live_predict([val1, val2, ..., val2000])
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from pipeline import PPGPipeline, analyze_ppg
from config import DATASET_PATH, LABEL_COLUMN


# ─── Live-sensor convenience function ─────────────────────────────────────────

def live_predict(signal: list | np.ndarray) -> dict:
    """Accept a real-time sensor reading and return the full analysis.

    This is the function to call from embedded / IoT code:

        from predict import live_predict
        result = live_predict(sensor_data)   # sensor_data = list[float], len 2000

    Args:
        signal: 1-D list or array of 2000 raw PPG amplitude values.

    Returns:
        Full result dict (ml_prediction, features, disorders, dosha, interpretation).
    """
    return analyze_ppg(signal)


# ─── Demo from dataset ────────────────────────────────────────────────────────

def predict_from_dataset(row_idx: int | None = None) -> dict:
    """Run inference on a sample drawn from PPG_Dataset.csv.

    Args:
        row_idx: Row to use.  None → a random row is chosen.

    Returns:
        Full result dict.
    """
    df = pd.read_csv(DATASET_PATH)
    if row_idx is None:
        row_idx = int(np.random.randint(0, len(df)))

    row = df.iloc[row_idx]
    true_label = row[LABEL_COLUMN]
    signal = row.drop(labels=[LABEL_COLUMN]).values.astype(np.float64)

    print(f"\n[predict.py] Using dataset row #{row_idx}  (True label: {true_label})\n")
    result = analyze_ppg(signal)

    # Append true label comparison
    predicted = result["ml_prediction"]["label"]
    match = "✓ CORRECT" if true_label in predicted or predicted in true_label else "✗ WRONG"
    print(f"  True Label : {true_label}")
    print(f"  Predicted  : {predicted}  →  {match}\n")

    return result


# ─── Predict from CSV file ────────────────────────────────────────────────────

def predict_from_file(filepath: str) -> dict:
    """Run inference from a CSV file containing a single sample row."""
    data = pd.read_csv(filepath, header=None).values.flatten().astype(np.float64)
    print(f"[predict.py] Loaded {len(data)} values from {filepath}\n")
    result = analyze_ppg(data)
    return result


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="PPG Inference Demo")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--row",  type=int, default=None,  help="Row index from dataset")
    group.add_argument("--file", type=str, default=None,  help="Path to single-row CSV")
    args = parser.parse_args()

    if args.file:
        predict_from_file(args.file)
    else:
        predict_from_dataset(args.row)


if __name__ == "__main__":
    main()
