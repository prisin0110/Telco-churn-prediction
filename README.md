# Telco Customer Churn Prediction

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange.svg)](https://scikit-learn.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.31-red.svg)](https://streamlit.io)
[![MLflow](https://img.shields.io/badge/MLflow-2.10-blue.svg)](https://mlflow.org)

A production-ready, end-to-end machine learning pipeline that predicts customer churn for a telecommunications company. Trained on the IBM Telco Customer Churn dataset using three explainable models with full experiment tracking, REST API, and interactive web dashboard.

---

## Business Problem

Customer churn — when a customer cancels their subscription — is one of the most costly problems in telecoms. Acquiring a new customer costs **5–7x more** than retaining an existing one.

**Goal**: Identify customers who are likely to churn *before* they do, so the business can intervene with targeted offers (discounts, service upgrades) to retain them.

**Impact**: Even a 5% reduction in churn rate can increase profitability by 25–95%.

---

## Dataset

**Source**: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) (no API key required)

| Property | Value |
|---|---|
| Rows | 7,043 customers |
| Features | 21 (demographics, services, billing) |
| Target | `Churn` (Yes/No) |
| Churn Rate | ~26.5% |
| Class Imbalance | Mild (73.5% No / 26.5% Yes) |

**Key columns**:
- `tenure`: Months as a customer (0–72)
- `Contract`: Month-to-month / One year / Two year
- `MonthlyCharges`, `TotalCharges`: Billing amounts
- `InternetService`, `TechSupport`, `OnlineSecurity`: Services subscribed

---

## Approach

### Feature Engineering (7 domain-driven features)

| Feature | Logic | Rationale |
|---|---|---|
| `tenure_group` | Binned tenure (0-12, 13-24, ...) | Non-linear tenure effect |
| `num_services` | Count of active add-on services | Service stickiness proxy |
| `is_new_customer` | tenure ≤ 6 months | First 6 months = highest risk |
| `charges_per_tenure` | MonthlyCharges / (tenure + 1) | Normalised spend |
| `has_security_tech` | OnlineSecurity OR TechSupport | Engagement proxy |
| `monthly_to_total_ratio` | MonthlyCharges / (TotalCharges + 1) | Detects recent price hikes |
| `is_month_to_month` | Contract == 'Month-to-month' | Strongest single predictor |

### Models Trained

| Model | Type | Advantage | Hyperparameters Tuned |
|---|---|---|---|
| Logistic Regression | Baseline | Interpretable coefficients | C (regularization) |
| Random Forest | Ensemble | Handles non-linearity, robust | n_estimators, max_depth |
| XGBoost | Gradient Boosting | Best tabular performance | learning_rate, max_depth |

All models trained with:
- **GridSearchCV** + **StratifiedKFold(5)** cross-validation
- **class_weight='balanced'** / **scale_pos_weight=3** for class imbalance
- Scored on **AUC-ROC** (not accuracy — imbalanced dataset)

### Evaluation Strategy

Primary metric: **AUC-ROC** — robust to class imbalance, measures discrimination ability across all thresholds.

Secondary metrics: PR-AUC, F1, Recall — catching churners (recall) is more valuable than avoiding false alarms.

---

## Model Performance

*(Results after training — your actual numbers may vary slightly)*

| Model | ROC-AUC | PR-AUC | F1 | Recall | Precision |
|---|---|---|---|---|---|
| Logistic Regression | ~0.84 | ~0.62 | ~0.60 | ~0.76 | ~0.49 |
| Random Forest | ~0.83 | ~0.63 | ~0.58 | ~0.72 | ~0.49 |
| **XGBoost** | **~0.85** | **~0.65** | **~0.62** | **~0.77** | **~0.52** |

> XGBoost typically wins on tabular data. Run training to see your exact results.

### Top Predictors of Churn (from feature importance)
1. **Contract type** — month-to-month customers churn 5x more
2. **Tenure** — new customers (< 12 months) churn most
3. **Fiber optic internet** — premium service, price-sensitive customers
4. **Lack of tech support / online security** — low engagement = easy to leave
5. **Electronic check payment** — manual payment = less commitment

---

## Project Structure

```
telco-churn-prediction/
├── data/
│   ├── raw/          # Downloaded CSV (gitignored)
│   └── processed/    # Train/test splits
├── notebooks/
│   └── 01_eda.ipynb  # Exploratory Data Analysis (15 sections)
├── src/
│   ├── data/
│   │   ├── download.py       # Fetch dataset from web
│   │   ├── loader.py         # RawDataLoader class
│   │   └── preprocessing.py  # DataPreprocessor class
│   ├── features/
│   │   └── build_features.py # FeatureEngineer + FeaturePipelineBuilder
│   ├── models/
│   │   ├── train.py          # ModelTrainer + training pipeline
│   │   └── predict.py        # ChurnPredictor (used by API + UI)
│   └── evaluation/
│       └── metrics.py        # Metrics, plots, reports
├── tests/                    # Unit tests (pytest)
├── app/
│   ├── main.py               # FastAPI (4 endpoints)
│   ├── schemas.py            # Pydantic request/response schemas
│   └── streamlit_app.py      # Interactive web UI
├── config/
│   └── config.yaml           # All configuration
├── outputs/
│   ├── models/               # Saved .joblib model files
│   ├── plots/                # Generated PNG plots
│   └── reports/              # model_comparison.json
├── Dockerfile
├── docker-compose.yml        # API + Streamlit + MLflow
└── requirements.txt
```

---

## Quick Start

### Prerequisites
- Python 3.10+
- pip

### 1. Clone and install

```bash
git clone https://github.com/your-username/telco-churn-prediction
cd telco-churn-prediction
pip install -r requirements.txt
pip install -e .
```

### 2. Download the dataset

```bash
python src/data/download.py
```

Downloads `WA_Fn-UseC_-Telco-Customer-Churn.csv` to `data/raw/`.

### 3. Explore the data (optional)

```bash
jupyter notebook notebooks/01_eda.ipynb
```

### 4. Train models

```bash
python src/models/train.py
```

This will:
- Preprocess data and save train/test splits
- Run GridSearchCV for 3 models with MLflow logging
- Save all models + best model to `outputs/models/`
- Generate evaluation plots to `outputs/plots/`
- Print a comparison table to console

### 5. View experiment tracking

```bash
mlflow ui --backend-store-uri mlruns
```

Open http://localhost:5000 to compare all experiments.

### 6. Run tests

```bash
pytest tests/ -v --cov=src
```

### 7. Start the API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs available at: http://localhost:8000/docs

### 8. Start the Streamlit UI

In a new terminal:

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501

---

## API Documentation

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API health and model status |
| GET | `/model-info` | Get loaded model metadata |
| POST | `/predict` | Predict churn for one customer |
| POST | `/batch-predict` | Predict churn for up to 1000 customers |

### Example: Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

**Response:**
```json
{
  "churn_probability": 0.7842,
  "churn_prediction": true,
  "risk_level": "High",
  "confidence": 0.2842,
  "model_used": "XGBClassifier"
}
```

### Example: Batch Prediction

```bash
curl -X POST http://localhost:8000/batch-predict \
  -H "Content-Type: application/json" \
  -d '{"customers": [...], "threshold": 0.5}'
```

**Response includes:**
- Individual predictions for each customer
- `total_customers`, `predicted_churners`
- `average_churn_probability`
- Risk level breakdown (high/medium/low counts)

---

## Docker Deployment

```bash
# Build and start all services (API + Streamlit + MLflow)
docker-compose up --build

# Services:
#   API:      http://localhost:8000
#   Swagger:  http://localhost:8000/docs
#   UI:       http://localhost:8501
#   MLflow:   http://localhost:5000

# Stop all services
docker-compose down
```

---

## Design Decisions

| Decision | Rationale |
|---|---|
| Stratified train/test split | Preserves 26.5% churn rate in both splits — prevents distribution mismatch |
| AUC-ROC as primary metric | Accuracy is misleading for imbalanced classes (73/26 split) |
| Separate FeatureEngineer from FeaturePipeline | Stateless vs stateful: prevents data leakage |
| joblib for model serialization | Optimized for numpy arrays/sklearn objects vs standard pickle |
| FastAPI lifespan context | Model loaded once at startup, not per request — fast inference |
| config.yaml for all settings | No magic numbers in code; easy to tune without code changes |

---

## Key Findings from EDA

1. **Contract type** is the strongest predictor: 88% of churners are on month-to-month contracts
2. **Tenure** — average churned customer has 18 months tenure vs 38 months for retained
3. **Fiber optic** customers churn at 42% vs 19% for DSL (likely price-driven)
4. **Electronic check** users churn at 45% — highest of all payment methods
5. **Without online security**: 42% churn vs 15% with it

---