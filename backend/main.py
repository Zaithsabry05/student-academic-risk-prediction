"""
Student Academic Risk Prediction — FastAPI Backend
==================================================

REST API that loads the trained scikit-learn Pipeline
(student_academic_risk_model.pkl) and exposes prediction endpoints.

Run:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import os

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Student Academic Risk Prediction API",
    description="Predict whether a student is academically at risk based on "
                "study, attendance, sleep, and demographic features.",
    version="1.0.0",
)

# Enable CORS so the Flask frontend (running on a different port) can call us
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # In production, restrict to your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Load the trained model pipeline
# ---------------------------------------------------------------------------
MODEL = None
MODEL_FILENAME = "student_academic_risk_model.pkl"


def _resolve_model_path() -> Path:
    """Locate the model file relative to this file or the project root."""
    candidates = [
        Path(MODEL_FILENAME),                                   # cwd
        Path(__file__).resolve().parent.parent / MODEL_FILENAME, # ../ from backend/
        Path(__file__).resolve().parent / MODEL_FILENAME,        # same dir
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Model file '{MODEL_FILENAME}' not found. "
        f"Tried: {[str(c) for c in candidates]}"
    )


@app.on_event("startup")
def load_model():
    global MODEL
    model_path = _resolve_model_path()
    MODEL = joblib.load(model_path)
    print(f"[FastAPI] Model loaded from {model_path}")


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------
class StudentInput(BaseModel):
    """Input features for a single student."""
    Study_Hours: float = Field(
        ..., ge=0, le=24,
        example=3.5,
        description="Average study hours per week",
    )
    Attendance: float = Field(
        ..., ge=0, le=200,
        example=85.0,
        description="Number of classes attended",
    )
    Assignment_Completion: float = Field(
        ..., ge=0, le=100,
        example=78.0,
        description="Assignment completion percentage",
    )
    Previous_Score: float = Field(
        ..., ge=0, le=100,
        example=72.0,
        description="Previous exam score percentage",
    )
    Sleep_Hours: float = Field(
        ..., ge=0, le=24,
        example=7.0,
        description="Average sleep hours per night",
    )
    Internet_Access: str = Field(
        ..., example="Yes",
        description="Has internet access (Yes/No)",
    )
    Part_Time_Job: str = Field(
        ..., example="No",
        description="Has a part-time job (Yes/No)",
    )
    Commute_Minutes: float = Field(
        ..., ge=0, le=300,
        example=30.0,
        description="Daily commute time in minutes",
    )

    @validator("Internet_Access", "Part_Time_Job")
    def _validate_yes_no(cls, v: str) -> str:
        if v not in ("Yes", "No"):
            raise ValueError("Must be 'Yes' or 'No'")
        return v


class PredictionResponse(BaseModel):
    """Response returned by the prediction endpoint."""
    prediction: int = Field(..., description="0 = Not At Risk, 1 = At Risk")
    prediction_label: str = Field(..., description="Human-readable label")
    probability_at_risk: float = Field(..., description="Probability of being at risk (0-1)")
    risk_level: str = Field(..., description="Low / Medium / High risk band")


def _risk_band(prob: float) -> str:
    if prob < 0.30:
        return "Low"
    if prob < 0.60:
        return "Medium"
    return "High"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/", tags=["Health"])
def root():
    return {
        "service": "Student Academic Risk Prediction API",
        "status": "running",
        "model_loaded": MODEL is not None,
        "endpoints": {
            "predict": "POST /predict",
            "health": "GET /health",
        },
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy", "model_loaded": MODEL is not None}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(student: StudentInput):
    """
    Predict academic risk for a single student.

    Returns the binary prediction, probability of being at risk,
    and a qualitative risk band.
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Build a single-row DataFrame with the exact column order the pipeline expects
    input_df = pd.DataFrame(
        [{
            "Study_Hours": student.Study_Hours,
            "Attendance": student.Attendance,
            "Assignment_Completion": student.Assignment_Completion,
            "Previous_Score": student.Previous_Score,
            "Sleep_Hours": student.Sleep_Hours,
            "Internet_Access": student.Internet_Access,
            "Part_Time_Job": student.Part_Time_Job,
            "Commute_Minutes": student.Commute_Minutes,
        }]
    )

    try:
        prediction = int(MODEL.predict(input_df)[0])
        probability = float(MODEL.predict_proba(input_df)[0][1])  # P(class=1)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    label = "At Risk" if prediction == 1 else "Not At Risk"
    risk_band = _risk_band(probability)

    return PredictionResponse(
        prediction=prediction,
        prediction_label=label,
        probability_at_risk=round(probability, 4),
        risk_level=risk_band,
    )
