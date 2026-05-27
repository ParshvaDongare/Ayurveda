# -*- coding: utf-8 -*-
"""
config.py — System-wide configuration constants for the PPG Cardiovascular & Dosha System
"""

# ─── Dataset ──────────────────────────────────────────────────────────────────
DATASET_PATH = "../PPG_Dataset.csv"
LABEL_COLUMN = "Label"
MODEL_SAVE_PATH = "models/ppg_rf_model.pkl"
SCALER_SAVE_PATH = "models/ppg_scaler.pkl"

# ─── Signal Sampling ──────────────────────────────────────────────────────────
SAMPLING_RATE = 125          # Hz — typical PPG sensor sampling rate
NUM_SIGNAL_FEATURES = 2000   # Number of raw waveform data points per sample

# ─── Label Mapping ────────────────────────────────────────────────────────────
LABEL_MAP = {"Normal": 0, "MI": 1}
INV_LABEL_MAP = {0: "Normal", 1: "MI (Cardiovascular Risk)"}

# ─── ML Model ─────────────────────────────────────────────────────────────────
TEST_SIZE = 0.20
RANDOM_STATE = 42
N_ESTIMATORS = 150          # Random Forest trees

# ─── Rule-based thresholds ────────────────────────────────────────────────────
HR_NORMAL_LOW = 60          # bpm
HR_NORMAL_HIGH = 100        # bpm
SPO2_THRESHOLD = 92         # % — below this → respiratory flag
STRESS_HR_THRESHOLD = 90    # combined with low HRV
STRESS_HRV_THRESHOLD = 40   # ms

# ─── Dosha thresholds ─────────────────────────────────────────────────────────
VATA_HRV_MIN = 60            # ms — high HRV
PITTA_HR_MIN = 85            # bpm — elevated HR
KAPHA_HR_MAX = 65            # bpm — low HR
