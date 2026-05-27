# -*- coding: utf-8 -*-
"""
disorder_detector.py — Rule-based cardiovascular disorder detection engine.

Implements the clinical decision rules:
  • Tachycardia   : HR > 100 bpm
  • Bradycardia   : HR < 60 bpm
  • Stress        : HR high AND HRV low
  • Respiratory   : SpO2 < 92 %
"""

from typing import Optional
from config import (
    HR_NORMAL_LOW, HR_NORMAL_HIGH,
    SPO2_THRESHOLD,
    STRESS_HR_THRESHOLD, STRESS_HRV_THRESHOLD,
)


def detect_disorders(
    hr: float,
    hrv: float,
    spo2: float,
    amplitude: Optional[float] = None,
) -> dict:
    """Apply rule-based disorder detection to extracted PPG features.

    Args:
        hr:        Heart rate in bpm.
        hrv:       Heart rate variability (SDNN) in ms.
        spo2:      Blood oxygen saturation in %.
        amplitude: Optional. Waveform amplitude (not used in rules but logged).

    Returns:
        Dict with keys:
            detected     (list[str])  — list of detected disorder names (empty = none)
            risk_level   (str)        — "Low" | "Moderate" | "High"
            details      (list[str])  — human-readable explanation per rule
    """
    detected: list[str] = []
    details: list[str] = []

    # ── Rule 1: Tachycardia ──────────────────────────────────────────────────
    if hr > HR_NORMAL_HIGH:
        detected.append("Tachycardia")
        details.append(
            f"HR = {hr:.1f} bpm exceeds the upper normal limit ({HR_NORMAL_HIGH} bpm)."
        )

    # ── Rule 2: Bradycardia ──────────────────────────────────────────────────
    if hr < HR_NORMAL_LOW:
        detected.append("Bradycardia")
        details.append(
            f"HR = {hr:.1f} bpm is below the lower normal limit ({HR_NORMAL_LOW} bpm)."
        )

    # ── Rule 3: Stress (high HR + depressed HRV) ─────────────────────────────
    if hr >= STRESS_HR_THRESHOLD and hrv < STRESS_HRV_THRESHOLD and hrv > 0:
        detected.append("Physiological Stress")
        details.append(
            f"Elevated HR ({hr:.1f} bpm) combined with suppressed HRV ({hrv:.1f} ms) "
            f"indicates autonomic stress response."
        )

    # ── Rule 4: Respiratory / Hypoxia flag ───────────────────────────────────
    if spo2 < SPO2_THRESHOLD:
        detected.append("Possible Respiratory Issue (Low SpO₂)")
        details.append(
            f"Simulated SpO₂ = {spo2:.1f}% is below the clinical threshold ({SPO2_THRESHOLD}%). "
            f"Consider pulse oximetry verification."
        )

    # ── Risk level summary ───────────────────────────────────────────────────
    n = len(detected)
    if n == 0:
        risk_level = "Low"
    elif n == 1:
        risk_level = "Moderate"
    else:
        risk_level = "High"

    return {
        "detected":   detected,
        "risk_level": risk_level,
        "details":    details,
    }


def format_disorder_report(disorder_result: dict) -> str:
    """Return a formatted string representation of the disorder detection result."""
    lines = []
    disorders = disorder_result["detected"]
    if not disorders:
        lines.append("  ✓  No rule-based disorders detected")
    else:
        for d in disorders:
            lines.append(f"  ⚠  {d}")
        lines.append("")
        for detail in disorder_result["details"]:
            lines.append(f"     → {detail}")

    lines.append(f"  Risk Level : {disorder_result['risk_level']}")
    return "\n".join(lines)
