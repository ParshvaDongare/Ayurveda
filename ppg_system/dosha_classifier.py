# -*- coding: utf-8 -*-
"""
dosha_classifier.py — Ayurvedic Dosha classification from PPG-derived features.

Dosha profiles (mapped to cardiovascular physiology):
  Vata  → High HRV, irregular rhythm, moderate amplitude (thin, dry nadi)
  Pitta → High HR, sharp peaks, medium HRV        (strong, bounding nadi)
  Kapha → Low HR, stable waveform, high amplitude  (slow, full nadi)

The classifier computes a continuous score for each dosha using fuzzy
membership functions, then returns the dominant type (or "Mixed" if scores
are within a tie-tolerance).
"""

import numpy as np
from config import VATA_HRV_MIN, PITTA_HR_MIN, KAPHA_HR_MAX


# ─── Fuzzy membership helpers ─────────────────────────────────────────────────

def _sigmoid(x: float, centre: float, slope: float) -> float:
    """Logistic sigmoid centred at `centre` with given `slope`."""
    return 1.0 / (1.0 + np.exp(-slope * (x - centre)))


def _inv_sigmoid(x: float, centre: float, slope: float) -> float:
    return 1.0 - _sigmoid(x, centre, slope)


# ─── Individual dosha score functions ─────────────────────────────────────────

def vata_score(hr: float, hrv: float, amplitude: float) -> float:
    """Vata score: high HRV + moderate HR + moderate/low amplitude.

    High score → more Vata-like.
    """
    hrv_score = _sigmoid(hrv, centre=VATA_HRV_MIN, slope=0.05)          # high HRV ↑
    hr_score  = _inv_sigmoid(hr, centre=75, slope=0.15)                  # moderate HR ↑ (not too fast)
    amp_score = _inv_sigmoid(amplitude, centre=0.5, slope=10.0)          # moderate/low amp ↑

    # Weighted average (HRV is main discriminator for Vata)
    score = 0.55 * hrv_score + 0.25 * hr_score + 0.20 * amp_score
    return round(float(score), 4)


def pitta_score(hr: float, hrv: float, amplitude: float) -> float:
    """Pitta score: high HR + medium HRV + moderate amplitude (sharp peaks).

    High score → more Pitta-like.
    """
    hr_score  = _sigmoid(hr, centre=PITTA_HR_MIN, slope=0.12)           # high HR ↑
    hrv_score = _inv_sigmoid(hrv, centre=50, slope=0.05)                 # medium-low HRV (not erratic)
    amp_score = _sigmoid(amplitude, centre=0.3, slope=8.0)               # some amplitude

    score = 0.50 * hr_score + 0.30 * hrv_score + 0.20 * amp_score
    return round(float(score), 4)


def kapha_score(hr: float, hrv: float, amplitude: float) -> float:
    """Kapha score: low HR + stable waveform (low HRV) + high amplitude.

    High score → more Kapha-like.
    """
    hr_score  = _inv_sigmoid(hr, centre=KAPHA_HR_MAX, slope=0.20)       # low HR ↑
    hrv_score = _inv_sigmoid(hrv, centre=45, slope=0.08)                 # low HRV (stable) ↑
    amp_score = _sigmoid(amplitude, centre=0.5, slope=8.0)               # high amplitude ↑

    score = 0.40 * hr_score + 0.25 * hrv_score + 0.35 * amp_score
    return round(float(score), 4)


# ─── Main classifier ──────────────────────────────────────────────────────────

def classify_dosha(hr: float, hrv: float, amplitude: float) -> dict:
    """Classify the dominant Ayurvedic dosha from PPG features.

    Args:
        hr:        Heart rate in bpm.
        hrv:       Heart rate variability (SDNN) in ms.
        amplitude: Peak-to-trough waveform amplitude.

    Returns:
        Dict with keys:
            dosha       (str)   — "Vata" | "Pitta" | "Kapha" | "Mixed"
            scores      (dict)  — Raw scores for each dosha (0–1)
            confidence  (float) — Confidence percentage (0–100)
            description (str)   — Clinical interpretation
    """
    scores = {
        "Vata":  vata_score(hr, hrv, amplitude),
        "Pitta": pitta_score(hr, hrv, amplitude),
        "Kapha": kapha_score(hr, hrv, amplitude),
    }

    # Normalise scores so they sum to 1 (for confidence)
    total = sum(scores.values())
    norm = {k: v / total for k, v in scores.items()} if total > 0 else scores

    dominant = max(norm, key=norm.get)
    confidence = round(norm[dominant] * 100, 1)

    # Mixed if top two are within 10% of each other
    sorted_scores = sorted(norm.values(), reverse=True)
    is_mixed = (sorted_scores[0] - sorted_scores[1]) < 0.10

    dosha = "Mixed" if is_mixed else dominant

    descriptions = {
        "Vata":  (
            "Vata nadi — Irregular, rapid, thin waveform. "
            "High HRV reflects autonomic fluctuation. "
            "Associated with anxiety, dryness, restlessness."
        ),
        "Pitta": (
            "Pitta nadi — Strong, bounding, forceful pulse. "
            "Elevated HR with sharp systolic peaks. "
            "Associated with inflammation, heat, intensity."
        ),
        "Kapha": (
            "Kapha nadi — Slow, full, wave-like, stable waveform. "
            "Low HR and high amplitude reflect robust perfusion. "
            "Associated with stability, heaviness, endurance."
        ),
        "Mixed": (
            "Mixed dosha constitution detected. "
            "No single dosha predominates — dual or tridosha pattern possible."
        ),
    }

    return {
        "dosha":       dosha,
        "scores":      {k: round(v * 100, 1) for k, v in norm.items()},
        "confidence":  confidence,
        "description": descriptions.get(dosha, ""),
    }


def format_dosha_report(dosha_result: dict) -> str:
    """Return a formatted string for console display."""
    lines = [
        f"  Dosha Type   : {dosha_result['dosha']}  "
        f"(Confidence: {dosha_result['confidence']:.1f}%)",
        f"  Scores       : Vata {dosha_result['scores']['Vata']:.1f}%  |  "
        f"Pitta {dosha_result['scores']['Pitta']:.1f}%  |  "
        f"Kapha {dosha_result['scores']['Kapha']:.1f}%",
        f"  Interpretation: {dosha_result['description']}",
    ]
    return "\n".join(lines)
