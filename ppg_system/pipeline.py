# -*- coding: utf-8 -*-
"""
pipeline.py — End-to-end PPG Cardiovascular & Dosha Analysis Pipeline.

Flow:
  Raw PPG Signal
    → Preprocessing (StandardScaler)
    → ML Prediction (Random Forest)
    → Feature Extraction (HR, HRV, Amplitude, …)
    → Rule-based Disorder Detection
    → Ayurvedic Dosha Classification
    → Final Output Report
"""

import numpy as np
import joblib
import os

from data_loader import preprocess_single_sample, load_scaler
from ml_model import load_model, predict_sample
from feature_extractor import extract_all_features
from disorder_detector import detect_disorders, format_disorder_report
from dosha_classifier import classify_dosha, format_dosha_report
from config import MODEL_SAVE_PATH, SCALER_SAVE_PATH


# ─── Banner helpers ────────────────────────────────────────────────────────────

_BANNER = """
╔══════════════════════════════════════════════════════════════╗
║   PPG Cardiovascular & Ayurvedic Dosha Analysis System      ║
║   v1.0  |  Random Forest + Rule Engine + Dosha Classifier   ║
╚══════════════════════════════════════════════════════════════╝
"""

def _section(title: str) -> str:
    return f"\n{'─'*62}\n  {title}\n{'─'*62}"


# ─── Pipeline class ───────────────────────────────────────────────────────────

class PPGPipeline:
    """Full end-to-end PPG analysis pipeline.

    Usage::

        pipeline = PPGPipeline()
        result   = pipeline.analyze(signal_list)
        pipeline.print_report(result)
    """

    def __init__(
        self,
        model_path:  str = MODEL_SAVE_PATH,
        scaler_path: str = SCALER_SAVE_PATH,
    ):
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError(
                f"Trained model/scaler not found at:\n"
                f"  Model : {model_path}\n"
                f"  Scaler: {scaler_path}\n"
                f"Run train.py first to generate these files."
            )
        self.clf    = load_model(model_path)
        self.scaler = load_scaler(scaler_path)

    # ── Core analysis ─────────────────────────────────────────────────────────

    def analyze(self, signal: list | np.ndarray) -> dict:
        """Run the complete pipeline on a raw PPG signal.

        Args:
            signal: List or 1-D numpy array of raw PPG amplitude values.
                    Length must match the training feature count (2000).

        Returns:
            A nested dict containing all results:
                ml_prediction, features, disorders, dosha, interpretation
        """
        signal_arr = np.array(signal, dtype=np.float64)

        # ── Step 1: Preprocess ───────────────────────────────────────────────
        X_scaled = preprocess_single_sample(signal_arr, self.scaler)

        # ── Step 2: ML Prediction ────────────────────────────────────────────
        ml_result = predict_sample(self.clf, X_scaled)

        # ── Step 3: Feature Extraction ───────────────────────────────────────
        features = extract_all_features(signal_arr)

        # ── Step 4: Rule-based Disorder Detection ────────────────────────────
        disorders = detect_disorders(
            hr        = features["hr"],
            hrv       = features["hrv"],
            spo2      = features["spo2"],
            amplitude = features["amplitude"],
        )

        # ── Step 5: Dosha Classification ─────────────────────────────────────
        dosha = classify_dosha(
            hr        = features["hr"],
            hrv       = features["hrv"],
            amplitude = features["amplitude"],
        )

        # ── Step 6: Final Interpretation ─────────────────────────────────────
        interpretation = self._build_interpretation(ml_result, disorders, dosha, features)

        return {
            "ml_prediction": ml_result,
            "features":      features,
            "disorders":     disorders,
            "dosha":         dosha,
            "interpretation":interpretation,
        }

    # ── Interpretation builder ────────────────────────────────────────────────

    @staticmethod
    def _build_interpretation(
        ml_result:  dict,
        disorders:  dict,
        dosha:      dict,
        features:   dict,
    ) -> str:
        """Compose a plain-English final interpretation summary."""
        lines = []

        # ML-based
        label = ml_result["label"]
        mi_prob = ml_result["proba"]["MI"]
        if ml_result["label_int"] == 1:
            lines.append(
                f"The ML model identifies this PPG pattern as consistent with "
                f"Myocardial Infarction risk (probability: {mi_prob:.1f}%). "
                f"Immediate medical evaluation is strongly recommended."
            )
        else:
            lines.append(
                f"The ML model classifies this signal as Normal "
                f"(MI probability: {mi_prob:.1f}%). "
                f"Routine monitoring is advised."
            )

        # Rule-based
        if disorders["detected"]:
            dis_list = ", ".join(disorders["detected"])
            lines.append(
                f"Rule-based analysis detected: {dis_list}. "
                f"Overall risk level: {disorders['risk_level']}."
            )
        else:
            lines.append("No rule-based disorders were detected.")

        # Dosha
        lines.append(
            f"Ayurvedic profile suggests predominant {dosha['dosha']} constitution "
            f"({dosha['confidence']:.1f}% confidence). {dosha['description']}"
        )

        return " ".join(lines)

    # ── Pretty printer ────────────────────────────────────────────────────────

    @staticmethod
    def print_report(result: dict) -> None:
        """Pretty-print the full analysis report to stdout."""
        print(_BANNER)

        # ML Prediction
        ml = result["ml_prediction"]
        print(_section("1. ML PREDICTION"))
        print(f"  Result      : {ml['label']}")
        print(f"  Probability : Normal {ml['proba']['Normal']:.1f}%  |  MI {ml['proba']['MI']:.1f}%")

        # Features
        f = result["features"]
        print(_section("2. EXTRACTED PPG FEATURES"))
        print(f"  Heart Rate          : {f['hr']:.1f} bpm")
        print(f"  Heart Rate Variab.  : {f['hrv']:.1f} ms (SDNN)")
        print(f"  Amplitude           : {f['amplitude']:.4f}")
        print(f"  Pulse Width         : {f['pulse_width_ms']:.1f} ms")
        print(f"  Dominant Frequency  : {f['dominant_freq']:.3f} Hz")
        print(f"  Simulated SpO₂      : {f['spo2']:.1f}%")

        # Disorders
        print(_section("3. DISORDER DETECTION (RULE-BASED)"))
        print(format_disorder_report(result["disorders"]))

        # Dosha
        print(_section("4. AYURVEDIC DOSHA CLASSIFICATION"))
        print(format_dosha_report(result["dosha"]))

        # Final interpretation
        print(_section("5. FINAL INTERPRETATION"))
        # Word-wrap at ~70 chars
        words = result["interpretation"].split()
        line, out = "", []
        for w in words:
            if len(line) + len(w) + 1 > 70:
                out.append("  " + line)
                line = w
            else:
                line = (line + " " + w).strip()
        if line:
            out.append("  " + line)
        print("\n".join(out))

        print("\n" + "═" * 62 + "\n")


# ─── Convenience function ─────────────────────────────────────────────────────

def analyze_ppg(signal: list | np.ndarray) -> dict:
    """One-liner: load pipeline from disk and run analysis.

    Suitable for real-time / sensor integration where you just want
    to call a single function with a list of 2000 signal values.

    Args:
        signal: Raw PPG amplitude array (length 2000).

    Returns:
        Full result dict (same as PPGPipeline.analyze).
    """
    pipeline = PPGPipeline()
    result = pipeline.analyze(signal)
    pipeline.print_report(result)
    return result
