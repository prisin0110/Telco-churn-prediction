"""
Pydantic schemas for the FastAPI application.

WHY PYDANTIC?
  Pydantic gives us automatic request validation for free.
  If a client sends "tenure": "hello" instead of a number,
  FastAPI returns a clear 422 error with exactly what's wrong —
  no if/else validation code needed.

  Think of schemas as a "contract" between the API and its clients:
  "Send me exactly this, and I'll guarantee you get exactly that back."
"""

from typing import Literal

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """
    Input schema for a single customer's features.

    All field names match the original dataset column names.
    Pydantic will automatically validate types and Literal values.
    """
    gender: Literal["Male", "Female"]
    SeniorCitizen: int = Field(ge=0, le=1, description="0 = No, 1 = Yes")
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=100, description="Number of months as customer")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(ge=0.0, description="Monthly bill amount in USD")
    TotalCharges: float = Field(ge=0.0, description="Total amount charged to date")

    class Config:
        json_schema_extra = {
            "example": {
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 85.0,
                "TotalCharges": 1020.0
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for a single prediction."""
    churn_probability: float = Field(
        description="Probability that this customer will churn (0.0 to 1.0)"
    )
    churn_prediction: bool = Field(
        description="True if predicted to churn (probability >= threshold)"
    )
    risk_level: Literal["Low", "Medium", "High"] = Field(
        description="Low (<0.3), Medium (0.3-0.6), High (>0.6)"
    )
    confidence: float = Field(
        description="Distance from the decision threshold (higher = more confident)"
    )
    model_used: str = Field(description="Name of the model that made this prediction")


class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions."""
    customers: list[CustomerFeatures] = Field(
        description="List of customer feature dicts (max 1000)"
    )
    threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Decision threshold for churn classification"
    )


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""
    predictions: list[PredictionResponse]
    total_customers: int
    predicted_churners: int
    average_churn_probability: float
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""
    status: str
    model_loaded: bool
    version: str = "1.0.0"


class ModelInfoResponse(BaseModel):
    """Response schema for model info endpoint."""
    model_type: str
    is_loaded: bool
    feature_count: int
    threshold: float
    model_path: str
