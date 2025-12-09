# app/app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd

app = FastAPI(title="Fraud Detection API", version="1.0")

# === Load model & preprocessing ===
MODEL_PATH = "../models/tuned_xgboost.pkl"   # change if needed
SCALER_PATH = "../models/scaler_amount_time.pkl"  # if you saved scaler, else None

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Could not load model at {MODEL_PATH}: {e}")

scaler = None
try:
    scaler = joblib.load(SCALER_PATH)
except Exception:
    scaler = None  # optional

# === Example feature names order ===
# Get feature names from training data saved file or insert here manually
# For safety, load feature order from a file saved during training (recommended)
FEATURE_ORDER_PATH = "../models/feature_order.txt"
try:
    with open(FEATURE_ORDER_PATH, "r") as f:
        FEATURE_ORDER = [line.strip() for line in f.readlines()]
except Exception:
    # fallback: user must ensure JSON keys are in correct order or supply features as array
    FEATURE_ORDER = None

class Transaction(BaseModel):
    # Either accept named features explicitly (example: V1..V28, scaled_amount, scaled_time)
    # Use Field(..., example=0.12) for good docs
    features: list[float] = Field(..., description="List of numeric features in the trained order")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH}

@app.post("/predict")
def predict(txn: Transaction):
    try:
        X = np.array(txn.features).reshape(1, -1)
        # if scaler exists and you need to scale columns (you already scaled in preprocessing)
        if scaler is not None and FEATURE_ORDER is not None:
            # assume scaler was fitted only for scaled_amount & scaled_time, otherwise preprocessing done earlier
            X = scaler.transform(X)
        # model prediction
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(X)[:, 1][0]
        elif hasattr(model, "decision_function"):
            # map decision score to pseudo-prob via sigmoid for API (optional)
            score = model.decision_function(X)[0]
            prob = 1 / (1 + np.exp(-score))
        else:
            pred = model.predict(X)[0]
            prob = float(pred)

        label = "Fraud" if prob >= 0.5 else "Legit"

        return {"fraud_probability": float(prob), "prediction": label}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
