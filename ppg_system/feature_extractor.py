# -*- coding: utf-8 -*-
"""
feature_extractor.py — Compute physiological features from a raw PPG signal array.

The PPG waveform time-series allows us to estimate:
  • Heart Rate (HR)           — beats per minute
  • Heart Rate Variability    — SDNN of inter-beat intervals (ms)
  • Amplitude                 — peak-to-trough voltage range
  • Pulse Width               — width at half-amplitude (samples → ms)
  • Dominant Frequency        — via FFT (Hz)
  • SpO2 (simulated)          — when real sensor data unavailable
"""

import numpy as np
from scipy.signal import find_peaks, butter, filtfilt
from config import SAMPLING_RATE


# ─── Bandpass filter helper ────────────────────────────────────────────────────

def _bandpass_filter(signal: np.ndarray, low: float = 0.5, high: float = 4.0) -> np.ndarray:
    """Apply a 2nd-order Butterworth bandpass filter (0.5–4 Hz → 30–240 BPM)."""
    nyq = SAMPLING_RATE / 2.0
    b, a = butter(2, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


# ─── Peak detection ────────────────────────────────────────────────────────────

def detect_peaks(signal: np.ndarray) -> np.ndarray:
    """Return indices of systolic (upward) peaks in the PPG waveform.

    Uses a minimum distance of SAMPLING_RATE * 0.4 s to avoid double-counting
    within the same beat (allows up to 150 BPM).
    """
    filtered = _bandpass_filter(signal)
    min_dist = max(int(SAMPLING_RATE * 0.40), 1)
    peaks, _ = find_peaks(filtered, distance=min_dist, prominence=np.std(filtered) * 0.3)
    return peaks


# ─── Heart Rate ────────────────────────────────────────────────────────────────

def compute_heart_rate(signal: np.ndarray) -> float:
    """Estimate Heart Rate in beats-per-minute from the signal.

    Algorithm: count systolic peaks, divide by signal duration in minutes.
    Falls back to FFT-based estimate when <2 peaks are detected.

    Returns:
        HR in bpm (float).
    """
    peaks = detect_peaks(signal)
    duration_min = len(signal) / SAMPLING_RATE / 60.0

    if len(peaks) >= 2:
        hr = len(peaks) / duration_min
        return round(float(hr), 2)

    # FFT fallback
    return compute_dominant_frequency(signal) * 60.0


# ─── Heart Rate Variability ────────────────────────────────────────────────────

def compute_hrv(signal: np.ndarray) -> float:
    """Compute SDNN (standard deviation of NN intervals) in milliseconds.

    Returns:
        HRV in ms. Returns 0.0 if insufficient peaks found.
    """
    peaks = detect_peaks(signal)
    if len(peaks) < 3:
        return 0.0

    rr_intervals_ms = np.diff(peaks) / SAMPLING_RATE * 1000.0  # samples → ms
    hrv = float(np.std(rr_intervals_ms))
    return round(hrv, 2)


# ─── Amplitude ────────────────────────────────────────────────────────────────

def compute_amplitude(signal: np.ndarray) -> float:
    """Peak-to-trough amplitude of the waveform.

    Returns:
        Amplitude (float, same units as signal).
    """
    return round(float(np.max(signal) - np.min(signal)), 4)


# ─── Pulse Width ──────────────────────────────────────────────────────────────

def compute_pulse_width(signal: np.ndarray) -> float:
    """Average pulse width at 50% of peak amplitude, in milliseconds.

    Returns:
        Mean half-amplitude width in ms. Returns 0.0 if no peaks found.
    """
    peaks = detect_peaks(signal)
    if len(peaks) == 0:
        return 0.0

    widths_ms = []
    half_amp = compute_amplitude(signal) / 2.0
    baseline = float(np.min(signal))
    threshold = baseline + half_amp

    for pk in peaks:
        # Search left for crossing
        left = pk
        while left > 0 and signal[left] > threshold:
            left -= 1
        # Search right for crossing
        right = pk
        while right < len(signal) - 1 and signal[right] > threshold:
            right += 1
        widths_ms.append((right - left) / SAMPLING_RATE * 1000.0)

    return round(float(np.mean(widths_ms)), 2) if widths_ms else 0.0


# ─── Dominant Frequency (FFT) ─────────────────────────────────────────────────

def compute_dominant_frequency(signal: np.ndarray) -> float:
    """Return the dominant frequency (Hz) in the physiological HR band 0.5–4 Hz.

    Returns:
        Dominant frequency in Hz.
    """
    n = len(signal)
    fft_vals = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLING_RATE)

    # Mask to physiological HR band
    mask = (freqs >= 0.5) & (freqs <= 4.0)
    if not mask.any():
        return 1.0  # fallback ~ 60 bpm

    dom_freq = freqs[mask][np.argmax(fft_vals[mask])]
    return round(float(dom_freq), 4)


# ─── SpO2 simulation ──────────────────────────────────────────────────────────

def simulate_spo2(signal: np.ndarray) -> float:
    """Simulate SpO2 from waveform morphology (perfusion index proxy).

    Real SpO2 needs two wavelengths (660 nm + 940 nm). When unavailable,
    we use amplitude as a perfusion proxy and map it to a plausible range.

    Returns:
        Simulated SpO2 percentage (float, 85–100 range).
    """
    amp = compute_amplitude(signal)
    # Normalise to ~[85, 100] — high amplitude → better perfusion → higher SpO2
    spo2 = 85.0 + min(amp / (amp + 0.5), 1.0) * 15.0
    return round(float(spo2), 1)


# ─── All-in-one extraction ────────────────────────────────────────────────────

def extract_all_features(signal: np.ndarray) -> dict:
    """Extract the full feature set from a raw PPG signal array.

    Args:
        signal: 1-D numpy array of PPG amplitude values.

    Returns:
        Dict with keys: hr, hrv, amplitude, pulse_width, dominant_freq, spo2.
    """
    sig = np.array(signal, dtype=np.float64)
    return {
        "hr":             compute_heart_rate(sig),
        "hrv":            compute_hrv(sig),
        "amplitude":      compute_amplitude(sig),
        "pulse_width_ms": compute_pulse_width(sig),
        "dominant_freq":  compute_dominant_frequency(sig),
        "spo2":           simulate_spo2(sig),
    }
