import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.features import build_clinical_features

app = FastAPI(
    title="ICU Sepsis Early-Warning API",
    description="Real-time clinical risk scoring with missing-lab imputation and calibrated thresholds.",
    version="1.0.0",
)

BUNDLE_PATH = "artifacts/sepsis_model_bundle.joblib"

class PatientVitals(BaseModel):
    patient_id: str = Field(..., example="ICU-BED-04")
    heart_rate: float = Field(..., ge=30, le=250, example=118.0)
    systolic_bp: float = Field(..., ge=40, le=260, example=88.0)
    resp_rate: float = Field(..., ge=5, le=60, example=26.0)
    temp_c: float = Field(..., ge=32.0, le=43.0, example=38.7)
    wbc_count: float | None = Field(default=None, example=16.4)
    lactate: float | None = Field(default=None, description="Optional if lab not yet resulted")

@app.post("/predict-risk")
def predict_sepsis_risk(vitals: PatientVitals):
    try:
        bundle = joblib.load(BUNDLE_PATH)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model artifact not trained yet.")

    raw_df = pd.DataFrame([vitals.model_dump(exclude={"patient_id"})])
    X_features, _ = build_clinical_features(raw_df, medians=bundle["medians"])

    risk_prob = float(bundle["model"].predict_proba(X_features)[0, 1])
    threshold = bundle["threshold"]

    if risk_prob >= threshold:
        alert_level = "CRITICAL_SEPSIS_ALERT"
    elif risk_prob >= (threshold * 0.6):
        alert_level = "MODERATE_WATCH"
    else:
        alert_level = "LOW_RISK"

    return {
        "patient_id": vitals.patient_id,
        "sepsis_probability": round(risk_prob, 3),
        "decision_threshold": round(threshold, 3),
        "shock_index": float(X_features["shock_index"].iloc[0]),
        "alert_level": alert_level,
    }
