"""
FastAPI backend for Airline Passenger Satisfaction prediction.

Run locally from the backend/ directory:
    uvicorn main:app --reload --port 8000
"""

from pathlib import Path
import json
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator


# ------------------------------------------------------------------------------
# Load saved ML artifacts once at startup so every request reuses them fast
# ------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

model = joblib.load(MODELS_DIR / "best_model.joblib")
scaler = joblib.load(MODELS_DIR / "scaler.joblib")
encoders = joblib.load(MODELS_DIR / "encoders.joblib")
feature_columns = joblib.load(MODELS_DIR / "feature_columns.joblib")

with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
    model_metadata = json.load(f)

BEST_MODEL_NAME = model_metadata.get("best_model_name", "XGBoost")
BINARY_ENCODERS = encoders["binary_label_encoders"]
CLASS_CATEGORIES = encoders["one_hot_class_categories"]
ARRIVAL_DELAY_MEDIAN = encoders["arrival_delay_median"]


class PassengerFeatures(BaseModel):
    """Input schema matching all 22 feature columns of the dataset (24 minus ID and Satisfaction)."""

    model_config = ConfigDict(populate_by_name=True)

    gender: Literal["Male", "Female"] = Field(..., alias="Gender")
    age: int = Field(..., ge=1, le=120, alias="Age")
    customer_type: Literal["First-time", "Returning"] = Field(..., alias="Customer Type")
    type_of_travel: Literal["Business", "Personal"] = Field(..., alias="Type of Travel")
    travel_class: Literal["Business", "Economy", "Economy Plus"] = Field(..., alias="Class")
    flight_distance: int = Field(..., ge=0, le=20000, alias="Flight Distance")
    departure_delay: float = Field(..., ge=0, le=5000, alias="Departure Delay")
    arrival_delay: Optional[float] = Field(default=None, ge=0, le=5000, alias="Arrival Delay")

    departure_and_arrival_time_convenience: int = Field(
        ..., ge=0, le=5, alias="Departure and Arrival Time Convenience"
    )
    ease_of_online_booking: int = Field(..., ge=0, le=5, alias="Ease of Online Booking")
    check_in_service: int = Field(..., ge=0, le=5, alias="Check-in Service")
    online_boarding: int = Field(..., ge=0, le=5, alias="Online Boarding")
    gate_location: int = Field(..., ge=0, le=5, alias="Gate Location")
    on_board_service: int = Field(..., ge=0, le=5, alias="On-board Service")
    seat_comfort: int = Field(..., ge=0, le=5, alias="Seat Comfort")
    leg_room_service: int = Field(..., ge=0, le=5, alias="Leg Room Service")
    cleanliness: int = Field(..., ge=0, le=5, alias="Cleanliness")
    food_and_drink: int = Field(..., ge=0, le=5, alias="Food and Drink")
    in_flight_service: int = Field(..., ge=0, le=5, alias="In-flight Service")
    in_flight_wifi_service: int = Field(..., ge=0, le=5, alias="In-flight Wifi Service")
    in_flight_entertainment: int = Field(..., ge=0, le=5, alias="In-flight Entertainment")
    baggage_handling: int = Field(..., ge=0, le=5, alias="Baggage Handling")

    @model_validator(mode="before")
    @classmethod
    def accept_delay_in_minutes_aliases(cls, data):
        """Allow optional '... in Minutes' keys if external callers use Kaggle's alternate names."""
        if isinstance(data, dict):
            normalized = dict(data)
            if "Departure Delay" not in normalized and "Departure Delay in Minutes" in normalized:
                normalized["Departure Delay"] = normalized["Departure Delay in Minutes"]
            if "Arrival Delay" not in normalized and "Arrival Delay in Minutes" in normalized:
                normalized["Arrival Delay"] = normalized["Arrival Delay in Minutes"]
            return normalized
        return data


def preprocess_input(payload: PassengerFeatures) -> pd.DataFrame:
    """Apply the exact same cleaning, encoding, column ordering, and scaling used during training."""
    raw_row = payload.model_dump(by_alias=True)

    # 1. Impute Arrival Delay with the training median if missing
    if raw_row["Arrival Delay"] is None:
        raw_row["Arrival Delay"] = ARRIVAL_DELAY_MEDIAN

    # 2. Label-encode binary categorical features using saved LabelEncoders
    for col, le in BINARY_ENCODERS.items():
        val = raw_row[col]
        if val not in le.classes_:
            raise HTTPException(status_code=422, detail=f"Unknown value '{val}' for '{col}'.")
        raw_row[col] = int(le.transform([val])[0])

    # 3. One-hot encode Class into the exact same Class_* columns
    chosen_class = raw_row.pop("Class")
    for cat in CLASS_CATEGORIES:
        raw_row[f"Class_{cat}"] = 1 if chosen_class == cat else 0

    # 4. Enforce exact column order expected by the scaler and model
    feature_df = pd.DataFrame([raw_row])[feature_columns]

    # 5. Scale using the StandardScaler fitted on training data
    scaled_values = scaler.transform(feature_df)
    return pd.DataFrame(scaled_values, columns=feature_columns)


app = FastAPI(
    title="Airline Passenger Satisfaction API",
    description="Predicts passenger satisfaction using the trained best ML classifier.",
    version="1.0.0",
)

# Enable CORS so the local React/Vite dev server can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    """Return service health and active model name."""
    return {"status": "ok", "model": BEST_MODEL_NAME}


@app.post("/predict")
def predict_satisfaction(passenger: PassengerFeatures):
    """Predict whether a passenger is satisfied and return the positive-class probability."""
    processed_df = preprocess_input(passenger)
    pred_class = int(model.predict(processed_df)[0])
    prob_satisfied = float(model.predict_proba(processed_df)[0, 1])

    prediction_label = "satisfied" if pred_class == 1 else "neutral or dissatisfied"
    return {
        "prediction": prediction_label,
        "probability_satisfied": round(prob_satisfied, 4),
    }
