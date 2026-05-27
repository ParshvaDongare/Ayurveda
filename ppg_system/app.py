# -*- coding: utf-8 -*-
"""
app.py  --  FastAPI backend for Nadi Chikitsak PPG Analysis System
            Serves main.html and streams sensor data + ML inference via WebSocket.
"""

import os
import sys
import asyncio
import json
import math
import random

import serial
import serial.tools.list_ports
import joblib
import numpy as np
from scipy import stats
from scipy.signal import find_peaks, butter, filtfilt

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import pandas as pd
import io

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LIBS_DIR = os.path.join(BASE_DIR, "libs")
MODEL_PATH = os.path.join(LIBS_DIR, "ppg_model.pkl")
SCALER_PATH = os.path.join(LIBS_DIR, "ppg_scaler.pkl")
META_PATH = os.path.join(LIBS_DIR, "ppg_meta.json")

# ---------------------------------------------------------------------------
# Load model (feature-based: 9 features from ppg_meta.json)
# ---------------------------------------------------------------------------
classifier = None
scaler = None
meta = None


def load_assets():
    global classifier, scaler, meta
    try:
        classifier = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        with open(META_PATH, "r") as f:
            meta = json.load(f)
        print(f"[NADI] Model loaded. Classes: {meta['classes']}  Accuracy: {meta['accuracy']:.2%}")
    except Exception as exc:
        print(f"[NADI] WARNING: Could not load model from libs/ -- {exc}")
        print("[NADI] ML inference will be skipped until model files are available.")


# ---------------------------------------------------------------------------
# Feature extraction (9 features matching ppg_meta.json)
# ---------------------------------------------------------------------------
SAMPLE_RATE = 125  # Hz


def extract_features(signal: list) -> dict:
    """Extract 9 features from a raw PPG segment using robust signal processing."""
    arr = np.array(signal, dtype=np.float64)
    n = len(arr)

    # Detrend (remove DC baseline)
    ac = arr - np.mean(arr)

    # Apply 2nd-order Butterworth bandpass filter (0.5-4.0 Hz)
    nyq = SAMPLE_RATE / 2.0
    b, a = butter(2, [0.5 / nyq, 4.0 / nyq], btype="band")
    
    try:
        filtered = filtfilt(b, a, ac)
    except Exception:
        filtered = ac # Fallback if signal is too short

    # --- Peak detection (robust) ---
    min_dist = max(int(SAMPLE_RATE * 0.40), 1)
    prominence_thresh = max(np.std(filtered) * 0.3, 0.001)
    peaks, _ = find_peaks(filtered, distance=min_dist, prominence=prominence_thresh)
    n_peaks = len(peaks)

    # --- HR (bpm) ---
    duration_min = n / SAMPLE_RATE / 60
    hr = round(n_peaks / duration_min, 2) if duration_min > 0 and n_peaks >= 2 else 75.0

    # --- HRV SDNN (ms) ---
    hrv = 0.0
    if n_peaks >= 3:
        rr_ms = np.diff(peaks) / SAMPLE_RATE * 1000
        hrv = round(float(np.std(rr_ms)), 2)

    # --- Dominant frequency (FFT) ---
    fft_vals = np.abs(np.fft.rfft(filtered))
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    # mask physiological range 0.5 -- 4 Hz
    mask = (freqs >= 0.5) & (freqs <= 4.0)
    dom_freq = float(freqs[mask][np.argmax(fft_vals[mask])]) if mask.any() else 1.25

    # If HR wasn't reliable (<2 peaks), estimate from FFT
    if n_peaks < 2:
        hr = round(dom_freq * 60, 2)

    # --- Amplitude ---
    amplitude = round(float(np.max(filtered) - np.min(filtered)), 4)

    # --- Pulse width (avg width at half-max) ---
    pulse_width = 0.0
    if n_peaks:
        widths = []
        half_amp = amplitude / 2.0
        baseline = float(np.min(filtered))
        threshold = baseline + half_amp

        for pi in peaks:
            l, r = pi, pi
            while l > 0 and filtered[l] > threshold:
                l -= 1
            while r < n - 1 and filtered[r] > threshold:
                r += 1
            widths.append((r - l) / SAMPLE_RATE)
        pulse_width = round(float(np.mean(widths)), 4)

    # --- SpO2 proxy (normalised amplitude ratio) ---
    mean_val = float(np.mean(arr))
    spo2_proxy = round(97.0 - (amplitude / mean_val * 5) if mean_val > 0 else 97.0, 2)
    spo2_proxy = max(85.0, min(100.0, spo2_proxy))

    # --- Skewness & kurtosis ---
    skewness = round(float(stats.skew(filtered)), 4)
    kurt = round(float(stats.kurtosis(filtered)), 4)

    return {
        "hr": hr,
        "hrv": hrv,
        "dom_freq": dom_freq,
        "amplitude": amplitude,
        "pulse_width": pulse_width,
        "spo2_proxy": spo2_proxy,
        "skewness": skewness,
        "kurtosis": kurt,
        "n_peaks": n_peaks,
    }


def run_inference(signal: list) -> dict:
    """Run the full pipeline: feature extraction + ML + disorders + dosha."""
    feats = extract_features(signal)

    # --- ML prediction ---
    ml_label = "Unknown"
    ml_prob_mi = 0.0
    ml_prob_normal = 0.0

    if classifier and scaler and meta:
        feat_vec = np.array([[feats[c] for c in meta["feature_cols"]]], dtype=np.float64)
        feat_scaled = scaler.transform(feat_vec)
        pred_int = int(classifier.predict(feat_scaled)[0])
        proba = classifier.predict_proba(feat_scaled)[0]
        # classes order from meta
        classes = meta["classes"]  # ["MI", "Normal"]
        normal_idx = classes.index("Normal") if "Normal" in classes else 1
        mi_idx = classes.index("MI") if "MI" in classes else 0
        ml_prob_mi = round(float(proba[mi_idx]) * 100, 1)
        ml_prob_normal = round(float(proba[normal_idx]) * 100, 1)
        ml_label = classes[pred_int]

    # --- Disorder detection (rule-based) ---
    disorders_found = []
    disorder_details = []

    if feats["hr"] > 100:
        disorders_found.append("Tachycardia")
        disorder_details.append(f"Heart rate {feats['hr']:.1f} bpm > 100 bpm upper limit")
    if feats["hr"] < 60:
        disorders_found.append("Bradycardia")
        disorder_details.append(f"Heart rate {feats['hr']:.1f} bpm < 60 bpm lower limit")
    if feats["hr"] >= 90 and feats["hrv"] < 40:
        disorders_found.append("Physiological Stress")
        disorder_details.append(f"Elevated HR ({feats['hr']:.1f} bpm) + low HRV ({feats['hrv']:.1f} ms)")
    if feats["spo2_proxy"] < 92:
        disorders_found.append("Possible Low SpO2")
        disorder_details.append(f"SpO2 estimate {feats['spo2_proxy']:.1f}% below 92%")
    if ml_label == "MI":
        disorders_found.append("Myocardial Infarction Risk (ML Detected)")
        disorder_details.append(f"Random Forest confidence: {ml_prob_mi:.1f}%")

    n_d = len(disorders_found)
    risk_level = "Low" if n_d == 0 else ("Moderate" if n_d == 1 else "High")

    # --- Dosha classification (fuzzy scores) ---
    hr, hrv, amp = feats["hr"], feats["hrv"], feats["amplitude"]

    def sigmoid(x, c, s):
        return 1.0 / (1.0 + math.exp(-s * (x - c)))

    def inv_sig(x, c, s):
        return 1.0 - sigmoid(x, c, s)

    scores = {
        "Vata":  0.55 * sigmoid(hrv, 60, 0.05) + 0.25 * inv_sig(hr, 75, 0.15) + 0.20 * inv_sig(amp, 0.5, 10),
        "Pitta": 0.50 * sigmoid(hr, 85, 0.12)  + 0.30 * inv_sig(hrv, 50, 0.05) + 0.20 * sigmoid(amp, 0.3, 8),
        "Kapha": 0.40 * inv_sig(hr, 65, 0.20)  + 0.25 * inv_sig(hrv, 45, 0.08) + 0.35 * sigmoid(amp, 0.5, 8),
    }
    total = sum(scores.values()) or 1
    norm = {k: v / total for k, v in scores.items()}
    dominant = max(norm, key=norm.get)
    confidence = round(norm[dominant] * 100, 1)
    sorted_vals = sorted(norm.values(), reverse=True)
    dosha = "Mixed" if (sorted_vals[0] - sorted_vals[1]) < 0.10 else dominant

    dosha_descriptions = {
        "Vata":  "Irregular, rapid, thin waveform. High HRV. Associated with anxiety, dryness, restlessness.",
        "Pitta": "Strong, bounding, forceful pulse. High HR, sharp peaks. Associated with inflammation and heat.",
        "Kapha": "Slow, full, wave-like, stable. Low HR, high amplitude. Associated with stability and endurance.",
        "Mixed": "No single dosha predominates. Dual or tridosha balance detected.",
    }
    dosha_advice = {
        "Vata":  "Diet: Warm, oily, cooked foods. Avoid cold/raw. Lifestyle: Regular sleep, gentle yoga, oil massage.",
        "Pitta": "Diet: Cooling foods (coconut, sweet fruits). Avoid spicy/fried. Lifestyle: Avoid midday heat, swimming.",
        "Kapha": "Diet: Light, warm, spicy foods. Avoid dairy and sweets. Lifestyle: Vigorous exercise, dry brushing.",
        "Mixed": "Maintain a balanced lifestyle. Moderate diet and regular routine.",
    }

    return {
        "features":  feats,
        "ml": {
            "label": ml_label,
            "prob_mi": ml_prob_mi,
            "prob_normal": ml_prob_normal,
        },
        "disorders": {
            "detected":  disorders_found,
            "details":   disorder_details,
            "risk_level": risk_level,
        },
        "dosha": {
            "dosha":       dosha,
            "scores":      {k: round(v * 100, 1) for k, v in norm.items()},
            "confidence":  confidence,
            "description": dosha_descriptions.get(dosha, ""),
            "advice":      dosha_advice.get(dosha, ""),
        },
    }


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_assets()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve local lib assets (CSS, JS)
app.mount("/libs", StaticFiles(directory=LIBS_DIR), name="libs")


@app.get("/", response_class=HTMLResponse)
async def get_index():
    path = os.path.join(BASE_DIR, "main.html")
    with open(path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


def get_serial_port():
    for p in serial.tools.list_ports.comports():
        if "COM" in p.device or "ttyACM" in p.device or "ttyUSB" in p.device:
            return p.device
    return None


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    port_name = get_serial_port()
    ser = None
    use_demo = False

    if port_name:
        try:
            ser = serial.Serial(port_name, 115200, timeout=0)
            print(f"[NADI] Serial connected: {port_name}")
        except Exception as exc:
            print(f"[NADI] Serial open failed ({port_name}): {exc}")
            ser = None

    if ser is None:
        await websocket.send_json({"type": "error", "message": "No device connected or Access Denied."})
        print("[NADI] Serial device error -- closing websocket.")
        await websocket.close()
        return

    # Buffer to accumulate vata signal for ML inference (125Hz x 8s = 1000 samples)
    INFER_EVERY = 1000
    buffer_v = []

    try:
        while True:
            raw = ser.readline()
            if raw:
                line = raw.decode("utf-8", errors="ignore").strip()
                if line:
                    await websocket.send_text(line)
                    import re
                    m = re.search(r"vata:([+-]?\d+(?:\.\d+)?)", line, re.IGNORECASE)
                    if m:
                        buffer_v.append(float(m.group(1)))
            else:
                await asyncio.sleep(0.001)

            # ---- ML inference every INFER_EVERY samples ----
            if len(buffer_v) >= INFER_EVERY:
                segment = buffer_v[-INFER_EVERY:]
                buffer_v = buffer_v[-250:]  # keep last 250 (overlap)
                try:
                    result = run_inference(segment)
                    await websocket.send_json({"type": "inference_result", "data": result})
                    print(f"[NADI] Inference sent: {result['dosha']['dosha']} | "
                          f"ML:{result['ml']['label']} | "
                          f"Disorders:{result['disorders']['detected']}")
                except Exception as exc:
                    print(f"[NADI] Inference error: {exc}")

    except WebSocketDisconnect:
        print("[NADI] WebSocket disconnected.")
    finally:
        if ser:
            ser.close()


@app.post("/upload_dataset")
async def upload_dataset(file: UploadFile = File(...)):
    """Accepts a CSV file, extracts a PPG signal, and returns ML analysis."""
    if not file.filename.endswith((".csv", ".xlsx", ".xls")):
        raise HTTPException(status_code=400, detail="Only CSV and Excel files are supported")
        
    try:
        contents = await file.read()
        if file.filename.endswith(".csv"):
            df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
        else:
            df = pd.read_excel(io.BytesIO(contents))
        
        # Try to find a 'vata' or 'ppg' column, otherwise use the first numeric column
        col_to_use = None
        for col in df.columns:
            if col.lower() in ["vata", "ppg", "signal", "value"]:
                col_to_use = col
                break
                
        if not col_to_use:
            # Fallback to first numeric column
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                col_to_use = numeric_cols[0]
            else:
                raise HTTPException(status_code=400, detail="No numeric columns found in CSV")
                
        # Extract the signal, max 5000 samples for processing speed
        signal = df[col_to_use].dropna().tolist()
        if len(signal) > 5000:
            signal = signal[:5000]
            
        if len(signal) < 100:
            raise HTTPException(status_code=400, detail="Signal too short (need at least 100 samples)")
            
        # Run inference
        result = run_inference(signal)
        return JSONResponse(content={"status": "success", "data": result})
        
    except Exception as e:
        print(f"[NADI] Error processing dataset: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
