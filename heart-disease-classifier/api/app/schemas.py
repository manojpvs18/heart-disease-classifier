"""
app/schemas.py
=================
Pydantic request/response models for the Heart Disease Prediction API.
"""

from pydantic import BaseModel, Field, field_validator


class PatientFeatures(BaseModel):
    """Raw patient record — matches the UCI Heart Disease schema exactly."""

    age: float = Field(..., ge=1, le=120, description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="0 = female, 1 = male")
    cp: int = Field(..., ge=1, le=4, description="Chest pain type (1-4)")
    trestbps: float = Field(..., ge=60, le=260, description="Resting blood pressure (mm Hg)")
    chol: float = Field(..., ge=80, le=700, description="Serum cholesterol (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl")
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG results (0-2)")
    thalach: float = Field(..., ge=50, le=250, description="Max heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise-induced angina")
    oldpeak: float = Field(..., ge=0, le=10, description="ST depression induced by exercise")
    slope: int = Field(..., ge=1, le=3, description="Slope of peak exercise ST segment")
    ca: int = Field(..., ge=0, le=4, description="Number of major vessels (0-3, 4=unknown)")
    thal: int = Field(..., ge=3, le=7, description="3=normal, 6=fixed defect, 7=reversible defect")

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
                "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
                "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
            }
        }
    }

    @field_validator("cp")
    @classmethod
    def validate_cp(cls, v):
        if v not in (1, 2, 3, 4):
            raise ValueError("cp must be one of 1, 2, 3, 4")
        return v

    @field_validator("thal")
    @classmethod
    def validate_thal(cls, v):
        if v not in (3, 6, 7):
            raise ValueError("thal must be one of 3, 6, 7")
        return v


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="0 = no disease, 1 = disease present")
    label: str = Field(..., description="Human-readable prediction label")
    confidence: float = Field(..., description="Model confidence in the predicted class (0-1)")
    disease_probability: float = Field(..., description="Raw predicted probability of class 1")
    risk_label: str = Field(..., description="Low / Moderate / High risk band")
    model_version: str = Field(..., description="Identifier of the served model")
    latency_ms: float = Field(..., description="Server-side inference time in milliseconds")


class BatchPredictionRequest(BaseModel):
    patients: list[PatientFeatures]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
