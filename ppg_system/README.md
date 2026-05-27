# PPG Cardiovascular & Dosha System — README

## Quick Start

```bash
# 1. Install Dependencies
pip install scikit-learn scipy joblib pandas numpy

# 2. Train the model (run once — saves models/ artefacts)
python -X utf8 train.py

# 3. Run inference on a dataset row
python -X utf8 predict.py --row 42

# 4. Run inference on a random row
python -X utf8 predict.py

# 5. Run inference from a CSV file (2000 values, no header)
python -X utf8 predict.py --file my_sensor_reading.csv
```

## Real-Time / Sensor Integration

```python
from predict import live_predict

sensor_values = [0.012, -0.003, ...]   # 2000 float values from PPG sensor
result = live_predict(sensor_values)

# Access results programmatically:
print(result["ml_prediction"]["label"])         # "Normal" or "MI (Cardiovascular Risk)"
print(result["features"]["hr"])                 # Heart Rate in bpm
print(result["features"]["hrv"])                # HRV SDNN in ms
print(result["disorders"]["detected"])          # list of detected disorders
print(result["dosha"]["dosha"])                 # "Vata"/"Pitta"/"Kapha"/"Mixed"
```

## Model Performance (Random Forest, 150 trees)

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 95.54% |
| Precision | 97.20% |
| Recall    | 93.82% |
| F1-Score  | 95.48% |

## File Structure

```
ppg_system/
├── config.py             # All constants (thresholds, paths, params)
├── data_loader.py        # Dataset loading, scaling, train-test split
├── feature_extractor.py  # HR, HRV, Amplitude, Pulse Width, FFT, SpO2
├── disorder_detector.py  # Rule-based disorder detection
├── dosha_classifier.py   # Fuzzy Ayurvedic dosha scoring
├── ml_model.py           # Random Forest train/evaluate/predict
├── pipeline.py           # End-to-end pipeline orchestration
├── train.py              # Training entry point
├── predict.py            # Inference entry point (+ live_predict API)
├── evaluate.py           # Standalone model evaluation
└── models/               # Saved model + scaler (auto-created)
    ├── ppg_rf_model.pkl
    └── ppg_scaler.pkl
```

## Dataset

- **File**: `PPG_Dataset.csv`
- **Shape**: 2576 rows × 2001 columns
- **Features**: 2000 raw PPG waveform amplitude values per sample
- **Labels**: `"Normal"` (1282 samples) | `"MI"` (1294 samples)
- **Sampling Rate assumed**: 125 Hz → ~16 seconds of signal per sample
