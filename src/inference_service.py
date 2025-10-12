# inference_service.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib
import os

# For LSTM
from tensorflow.keras.models import load_model

app = FastAPI()

# === Paths ===
LSTM_MODEL_PATH = "models/lstm_ids_model.h5"
RF_MODEL_PATH   = "models/rf_baseline.pkl"
SCALER_PATH     = "models/scaler.pkl"

# === Load scaler ===
scaler = None
if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)
    print(f"✅ Scaler loaded from {SCALER_PATH}")
else:
    print("⚠️ Scaler not found. Predictions may be off.")

# === Load models ===
model_lstm = None
model_rf   = None

if os.path.exists(LSTM_MODEL_PATH):
    model_lstm = load_model(LSTM_MODEL_PATH)
    print(f"✅ LSTM model loaded from {LSTM_MODEL_PATH}")

if os.path.exists(RF_MODEL_PATH):
    model_rf = joblib.load(RF_MODEL_PATH)
    print(f"✅ RandomForest model loaded from {RF_MODEL_PATH}")


# === Input schema ===
class WindowPayload(BaseModel):
    window: list[list[float]]


@app.get("/")
def root():
    return {"status": "ok", "models": {
        "lstm": model_lstm is not None,
        "rf": model_rf is not None
    }}


@app.post("/predict/{model_name}")
def predict(model_name: str, payload: WindowPayload):
    # Convert to numpy
    window = np.array(payload.window, dtype=np.float32)

    # Accept either (60, n_features) or (1,60,n_features)
    if window.ndim == 3:
        window = window.squeeze(axis=0)
    if window.ndim != 2:
        raise HTTPException(status_code=422, detail="window must be 2D (60, n_features)")
    if window.shape[0] != 60:
        raise HTTPException(status_code=422, detail=f"window must have 60 timesteps; got {window.shape[0]}")

    n_features = window.shape[1]

    # === Scaling ===
    if scaler is not None:
        try:
            window = scaler.transform(window)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Scaler transform failed: {e}")

    # === Choose model ===
    if model_name == "lstm":
        if model_lstm is None:
            raise HTTPException(status_code=404, detail="LSTM model not available")
        window = window.reshape(1, 60, n_features).astype(np.float32)
        prob = float(model_lstm.predict(window, verbose=0)[0][0])

    elif model_name == "rf":
        if model_rf is None:
            raise HTTPException(status_code=404, detail="RandomForest model not available")
        # RF expects flattened input
        window = window.reshape(1, -1)
        prob = float(model_rf.predict_proba(window)[0][1])

    else:
        raise HTTPException(status_code=400, detail="Unknown model. Use 'lstm' or 'rf'.")

    label = 1 if prob >= 0.5 else 0
    return {"model": model_name, "probability": prob, "label": label}
