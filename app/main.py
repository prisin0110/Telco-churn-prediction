"""
FastAPI application for Telco Customer Churn Prediction.

WHY FASTAPI?
  - Automatic OpenAPI (Swagger) documentation at /docs
  - Built-in request validation via Pydantic (no manual if/else checks)
  - Async-ready and production-fast (built on Starlette)
  - Type hints everywhere = self-documenting code

HOW IT WORKS (simple explanation):
  1. When the server starts, we load the ML model into memory ONCE.
  2. Each HTTP request just calls model.predict() on the input.
  3. The model stays loaded between requests (no disk reads per prediction).

ENDPOINTS:
  GET  /health        - Is the server alive? Is the model loaded?
  GET  /model-info    - What model is loaded? How many features?
  POST /predict       - Predict churn for ONE customer
  POST /batch-predict - Predict churn for up to 1000 customers

USAGE:
  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
  Then visit: http://localhost:8000/docs
"""

import os
import sys
from contextlib import asynccontextmanager

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from src.models.predict import ChurnPredictor

# ─────────────────────────────────────────────
# Global predictor — loaded once at startup
# ─────────────────────────────────────────────
predictor: ChurnPredictor = None
config: dict = None


def load_app_config(config_path: str = "config/config.yaml") -> dict:
    """Load YAML config file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.

    WHY LIFESPAN INSTEAD OF @app.on_event?
      @app.on_event("startup") is deprecated in FastAPI 0.95+.
      The lifespan pattern is the modern approach — it handles both
      startup and shutdown cleanly using a context manager.

    Startup: load model into memory
    Shutdown: cleanup (log message)
    """
    global predictor, config

    logger.remove()
    logger.add(sys.stdout, format="{time:HH:mm:ss} | {level} | {message}", level="INFO")

    logger.info("Starting Telco Churn API...")
    config = load_app_config()
    predictor = ChurnPredictor(config)

    try:
        predictor.load()
        logger.info(f"Model loaded: {predictor._model_type}")
    except FileNotFoundError as e:
        logger.warning(f"Model not found: {e}. Predictions will fail until model is trained.")

    yield  # API is now running and handling requests

    logger.info("Shutting down API.")


# ─────────────────────────────────────────────
# Create FastAPI app
# ─────────────────────────────────────────────
app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description=(
        "Predicts the probability that a telecom customer will cancel their subscription. "
        "Trained on the IBM Telco Customer Churn dataset using XGBoost/Random Forest/Logistic Regression.\n\n"
        "**Source**: [GitHub Repository](https://github.com/your-username/telco-churn-prediction)"
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow Streamlit app (localhost:8501) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="API health check"
)
async def health_check() -> HealthResponse:
    """
    Check if the API is running and the model is loaded.

    Returns 200 with model_loaded=True if ready for predictions.
    """
    return HealthResponse(
        status="healthy",
        model_loaded=predictor._is_loaded if predictor else False,
        version="1.0.0"
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    tags=["Model"],
    summary="Get model metadata"
)
async def model_info() -> ModelInfoResponse:
    """
    Return metadata about the currently loaded model.

    Useful for debugging and displaying model info in the UI.
    """
    if not predictor:
        raise HTTPException(status_code=503, detail="Model not initialized")

    info = predictor.get_model_info()
    return ModelInfoResponse(**info)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Predict churn for a single customer"
)
async def predict_single(customer: CustomerFeatures) -> PredictionResponse:
    """
    Predict the churn probability for a single customer.

    **Request**: Customer features (see schema below for field descriptions)

    **Response**:
    - `churn_probability`: 0.0 to 1.0 (higher = more likely to churn)
    - `churn_prediction`: True/False based on 0.5 threshold
    - `risk_level`: Low / Medium / High
    - `confidence`: Distance from threshold (higher = more certain)

    **Example**: A customer on month-to-month contract with fiber optic internet
    and no online security, tenure=12 months, paying $85/month will likely
    have a high churn probability.
    """
    if not predictor or not predictor._is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run 'python src/models/train.py' first."
        )

    try:
        customer_dict = customer.model_dump()
        result = predictor.predict_single(customer_dict)
        return PredictionResponse(
            **result,
            model_used=predictor._model_type or "unknown"
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post(
    "/batch-predict",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
    summary="Predict churn for multiple customers"
)
async def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """
    Predict churn for a list of customers (up to 1000).

    More efficient than calling /predict in a loop because preprocessing
    runs once on the entire batch.

    Returns individual predictions + aggregate statistics:
    - Total customers analyzed
    - Number predicted to churn
    - Average churn probability
    - Risk level breakdown (Low/Medium/High counts)
    """
    if not predictor or not predictor._is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run 'python src/models/train.py' first."
        )

    max_batch = config["api"].get("max_batch_size", 1000)
    if len(request.customers) > max_batch:
        raise HTTPException(
            status_code=422,
            detail=f"Batch size {len(request.customers)} exceeds maximum of {max_batch}"
        )

    if len(request.customers) == 0:
        raise HTTPException(status_code=422, detail="Batch must contain at least one customer")

    try:
        customers_list = [c.model_dump() for c in request.customers]
        raw_results = predictor.predict_batch(customers_list, threshold=request.threshold)

        predictions = [
            PredictionResponse(**r, model_used=predictor._model_type or "unknown")
            for r in raw_results
        ]

        predicted_churners = sum(1 for p in predictions if p.churn_prediction)
        avg_prob = sum(p.churn_probability for p in predictions) / len(predictions)
        risk_counts = {
            "high_risk_count": sum(1 for p in predictions if p.risk_level == "High"),
            "medium_risk_count": sum(1 for p in predictions if p.risk_level == "Medium"),
            "low_risk_count": sum(1 for p in predictions if p.risk_level == "Low"),
        }

        return BatchPredictionResponse(
            predictions=predictions,
            total_customers=len(predictions),
            predicted_churners=predicted_churners,
            average_churn_probability=round(avg_prob, 4),
            **risk_counts
        )
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


# ─────────────────────────────────────────────
# Exception handlers
# ─────────────────────────────────────────────

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Catch-all exception handler to return JSON instead of HTML."""
    from fastapi.responses import JSONResponse
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Check server logs."}
    )
