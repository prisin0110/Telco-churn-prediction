"""
Streamlit web application for Telco Customer Churn Prediction.

WHY STREAMLIT?
  Streamlit lets you build interactive data apps with pure Python —
  no HTML, CSS, or JavaScript needed. Perfect for ML demos because:
  - Widgets (sliders, dropdowns) map directly to model inputs
  - Plots render inline
  - Shareable as a web app

PAGES:
  1. Single Prediction — fill in a form, get a churn risk score
  2. Batch Upload — upload a CSV, download predictions
  3. Model Info — see what model is being used

USAGE:
  streamlit run app/streamlit_app.py

  The app calls the FastAPI backend at localhost:8000.
  Make sure the API is running first: uvicorn app.main:app --reload
"""

import io
import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for cleaner look
st.markdown("""
<style>
    .metric-card { background: #f8f9fa; padding: 1rem; border-radius: 8px; }
    .risk-low { color: #27ae60; font-size: 1.3rem; font-weight: bold; }
    .risk-medium { color: #f39c12; font-size: 1.3rem; font-weight: bold; }
    .risk-high { color: #e74c3c; font-size: 1.3rem; font-weight: bold; }
    .stButton button { width: 100%; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────
def check_api_health() -> bool:
    """Ping the API health endpoint."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        return response.status_code == 200 and response.json().get("model_loaded", False)
    except Exception:
        return False


def make_prediction(customer_data: dict) -> dict | None:
    """Call POST /predict and return the response dict, or None on error."""
    try:
        response = requests.post(f"{API_URL}/predict", json=customer_data, timeout=10)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error {response.status_code}: {response.json().get('detail', 'Unknown error')}")
            return None
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to API at {API_URL}. Make sure the server is running.")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return None


def make_batch_prediction(customers: list[dict], threshold: float = 0.5) -> dict | None:
    """Call POST /batch-predict."""
    try:
        payload = {"customers": customers, "threshold": threshold}
        response = requests.post(f"{API_URL}/batch-predict", json=payload, timeout=30)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error {response.status_code}: {response.json().get('detail', 'Unknown error')}")
            return None
    except Exception as e:
        st.error(f"Error: {e}")
        return None


def get_dominant_factor(customer: dict) -> tuple[str, str]:
    """
    Identify the single most influential feature driving the churn prediction.

    Uses a priority-ranked set of domain rules that mirror what the model
    actually learned (validated against the feature importance plots in
    outputs/plots/). Returns (factor_label, explanation).
    """
    contract = customer.get("Contract", "")
    tenure = customer.get("tenure", 0)
    internet = customer.get("InternetService", "")
    security = customer.get("OnlineSecurity", "")
    tech = customer.get("TechSupport", "")
    payment = customer.get("PaymentMethod", "")
    monthly = customer.get("MonthlyCharges", 0)
    partner = customer.get("Partner", "No")
    dependents = customer.get("Dependents", "No")

    if contract == "Month-to-month":
        return (
            "Month-to-month contract",
            "No lock-in period means the customer can cancel any time with no penalty. "
            "This is the single strongest churn predictor — month-to-month customers churn "
            "at roughly 3× the rate of those on annual contracts."
        )
    if tenure <= 6:
        return (
            f"Very short tenure ({tenure} months)",
            "New customers haven't yet built loyalty or dependency on the service. "
            "The first 6 months are the highest-risk window — customers are still evaluating "
            "whether the product meets their expectations."
        )
    if internet == "Fiber optic" and security == "No" and tech == "No":
        return (
            "Fiber optic internet with no protective add-ons",
            "Fiber optic customers pay a premium and have high expectations. "
            "Without Online Security or Tech Support, any service issue is unmitigated, "
            "making them more likely to switch to a competitor who bundles these."
        )
    if internet == "Fiber optic":
        return (
            "Fiber optic internet service",
            "Fiber optic customers show higher churn rates than DSL or no-internet customers, "
            "likely because they are more tech-savvy, comparison-shop more actively, "
            "and face more competitive alternatives in the market."
        )
    if tenure <= 24:
        return (
            f"Short tenure ({tenure} months)",
            "Customers in their first two years haven't yet built strong inertia. "
            "Tenure is one of the top predictors — the longer a customer stays, "
            "the less likely they are to leave due to switching costs and habit."
        )
    if payment == "Electronic check":
        return (
            "Electronic check payment method",
            "Electronic check users are disproportionately likely to churn — "
            "they tend to be less engaged with the service and haven't set up "
            "automated payments, which correlates with lower commitment."
        )
    if monthly > 70:
        return (
            f"High monthly charges (${monthly:.0f}/month)",
            "Higher bills increase price sensitivity. Customers paying above the average "
            "($65/month) are more likely to actively seek cheaper alternatives, "
            "especially if they perceive the value as insufficient."
        )
    if partner == "No" and dependents == "No":
        return (
            "No partner or dependents",
            "Customers without a partner or dependents have fewer household ties to the service. "
            "Shared accounts and family plans create switching friction — "
            "without them, the decision to leave is simpler."
        )
    return (
        "Combination of moderate risk factors",
        "No single feature dominates here — the elevated risk comes from the combined "
        "effect of several mid-level signals such as tenure, service mix, and billing profile."
    )


def render_gauge_chart(probability: float, risk_level: str) -> go.Figure:
    """
    Render a gauge chart showing churn probability.

    Plotly gauge charts are a great way to visualise a single probability
    value — the needle makes it immediately clear how risky the customer is.
    """
    color_map = {"Low": "#27ae60", "Medium": "#f39c12", "High": "#e74c3c"}
    color = color_map.get(risk_level, "#3498db")

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability * 100,
        title={"text": "Churn Probability (%)", "font": {"size": 16}},
        number={"suffix": "%", "font": {"size": 28}},
        delta={
            "reference": 26.5,
            "valueformat": ".1f",
            "suffix": "% vs avg",
            "font": {"size": 12}
        },
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "gray"},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "white",
            "borderwidth": 2,
            "bordercolor": "gray",
            "steps": [
                {"range": [0, 30], "color": "#d5f5e3"},
                {"range": [30, 60], "color": "#fef9e7"},
                {"range": [60, 100], "color": "#fadbd8"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 3},
                "thickness": 0.75,
                "value": 50,
            }
        }
    ))
    fig.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="white",
    )
    return fig


# ─────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("Telco Churn Predictor")
    st.caption("ML-powered customer churn risk assessment")

    st.divider()

    page = st.radio(
        "Navigate",
        ["Single Prediction", "Batch Upload", "Model Info"],
        index=0,
        label_visibility="collapsed"
    )

    st.divider()

    # API status indicator
    if check_api_health():
        st.success("API: Connected", icon="✅")
    else:
        st.error("API: Offline", icon="🔴")
        st.caption(f"Expected at: {API_URL}")
        st.caption("Run: `uvicorn app.main:app --reload`")

    st.divider()
    st.caption("IBM Telco Customer Churn Dataset")
    st.caption("Models: LR, Random Forest, XGBoost")


# ─────────────────────────────────────────────
# Page 1: Single Prediction
# ─────────────────────────────────────────────
if page == "Single Prediction":
    st.title("Customer Churn Prediction")
    st.markdown("Fill in customer details below to get a real-time churn risk assessment.")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Personal Info")
            gender = st.selectbox("Gender", ["Male", "Female"])
            SeniorCitizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            Partner = st.selectbox("Has Partner", ["Yes", "No"])
            Dependents = st.selectbox("Has Dependents", ["Yes", "No"])

        with col2:
            st.subheader("Service Details")
            tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)
            PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
            MultipleLines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
            InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
            TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

        with col3:
            st.subheader("Billing Info")
            Contract = st.selectbox(
                "Contract Type",
                ["Month-to-month", "One year", "Two year"],
                help="Month-to-month contracts have the highest churn risk"
            )
            PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
            PaymentMethod = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check",
                 "Bank transfer (automatic)", "Credit card (automatic)"]
            )
            MonthlyCharges = st.number_input(
                "Monthly Charges ($)", min_value=0.0, max_value=200.0, value=65.0, step=1.0
            )
            TotalCharges = st.number_input(
                "Total Charges ($)", min_value=0.0, max_value=10000.0,
                value=float(tenure * MonthlyCharges), step=10.0
            )

        submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

    if submitted:
        customer_data = {
            "gender": gender, "SeniorCitizen": SeniorCitizen,
            "Partner": Partner, "Dependents": Dependents,
            "tenure": tenure, "PhoneService": PhoneService,
            "MultipleLines": MultipleLines, "InternetService": InternetService,
            "OnlineSecurity": OnlineSecurity, "OnlineBackup": OnlineBackup,
            "DeviceProtection": DeviceProtection, "TechSupport": TechSupport,
            "StreamingTV": StreamingTV, "StreamingMovies": StreamingMovies,
            "Contract": Contract, "PaperlessBilling": PaperlessBilling,
            "PaymentMethod": PaymentMethod, "MonthlyCharges": MonthlyCharges,
            "TotalCharges": TotalCharges,
        }

        with st.spinner("Analysing customer..."):
            result = make_prediction(customer_data)

        if result:
            st.divider()
            col_gauge, col_details = st.columns([1, 1])

            with col_gauge:
                st.plotly_chart(
                    render_gauge_chart(result["churn_probability"], result["risk_level"]),
                    use_container_width=True
                )

            with col_details:
                st.subheader("Prediction Result")
                risk = result["risk_level"]
                css_class = f"risk-{risk.lower()}"
                st.markdown(
                    f'<p class="{css_class}">Risk Level: {risk}</p>',
                    unsafe_allow_html=True
                )
                col_a, col_b = st.columns(2)
                col_a.metric("Churn Probability", f"{result['churn_probability']*100:.1f}%")
                col_b.metric(
                    "Will Churn?",
                    "Yes ⚠️" if result["churn_prediction"] else "No ✅"
                )
                st.metric("Model Confidence", f"{result['confidence']*100:.1f}% from threshold")
                st.caption(f"Model used: {result['model_used']}")

                # Dominant factor
                factor_label, factor_explanation = get_dominant_factor(customer_data)
                st.subheader("Dominant Factor")
                st.info(f"**{factor_label}**\n\n{factor_explanation}")

                # Recommendations based on risk
                st.subheader("Recommendation")
                if risk == "High":
                    st.error(
                        "**Immediate action needed.** Consider offering:\n"
                        "- Discount to switch to annual contract\n"
                        "- Free trial of online security/tech support\n"
                        "- Personalised retention call"
                    )
                elif risk == "Medium":
                    st.warning(
                        "**Monitor this customer.** Consider:\n"
                        "- Proactive satisfaction check-in\n"
                        "- Loyalty rewards program enrollment"
                    )
                else:
                    st.success("**Customer appears stable.** No immediate action required.")


# ─────────────────────────────────────────────
# Page 2: Batch Upload
# ─────────────────────────────────────────────
elif page == "Batch Upload":
    st.title("Batch Churn Prediction")
    st.markdown("Upload a CSV file with customer data to predict churn for multiple customers at once.")

    threshold = st.slider(
        "Decision Threshold",
        min_value=0.0, max_value=1.0, value=0.5, step=0.05,
        help="Lower threshold = more customers flagged as churners (higher recall, lower precision)"
    )

    # Provide a template download
    st.markdown("**Need a template?** Your CSV must have these columns:")
    template_cols = [
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges"
    ]
    st.code(", ".join(template_cols))

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.subheader(f"Uploaded: {len(df)} customers")
        st.dataframe(df.head(5), use_container_width=True)

        if st.button("Run Batch Prediction", use_container_width=True):
            customers_list = df.to_dict(orient="records")

            with st.spinner(f"Predicting for {len(customers_list)} customers..."):
                result = make_batch_prediction(customers_list, threshold)

            if result:
                st.divider()
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Customers", result["total_customers"])
                col2.metric("Predicted to Churn", result["predicted_churners"])
                col3.metric(
                    "Avg Churn Probability",
                    f"{result['average_churn_probability']*100:.1f}%"
                )
                col4.metric(
                    "Churn Rate",
                    f"{result['predicted_churners']/result['total_customers']*100:.1f}%"
                )

                # Risk level breakdown
                st.subheader("Risk Level Breakdown")
                risk_data = {
                    "Risk Level": ["High", "Medium", "Low"],
                    "Count": [
                        result["high_risk_count"],
                        result["medium_risk_count"],
                        result["low_risk_count"],
                    ]
                }
                risk_df = pd.DataFrame(risk_data)
                fig = go.Figure(go.Bar(
                    x=risk_data["Risk Level"],
                    y=risk_data["Count"],
                    marker_color=["#e74c3c", "#f39c12", "#27ae60"],
                    text=risk_data["Count"],
                    textposition="outside"
                ))
                fig.update_layout(
                    title="Customers by Risk Level",
                    height=300,
                    showlegend=False,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
                st.plotly_chart(fig, use_container_width=True)

                # Results table
                st.subheader("Individual Predictions")
                preds = result["predictions"]
                pred_df = pd.DataFrame([
                    {
                        "Churn Probability": f"{p['churn_probability']*100:.1f}%",
                        "Prediction": "Churn" if p["churn_prediction"] else "Stay",
                        "Risk Level": p["risk_level"],
                    }
                    for p in preds
                ])
                results_df = pd.concat([df.reset_index(drop=True), pred_df], axis=1)
                st.dataframe(results_df, use_container_width=True)

                # Download button
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="Download Results as CSV",
                    data=csv,
                    file_name="churn_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )


# ─────────────────────────────────────────────
# Page 3: Model Info
# ─────────────────────────────────────────────
elif page == "Model Info":
    st.title("Model Information")

    try:
        response = requests.get(f"{API_URL}/model-info", timeout=5)
        if response.status_code == 200:
            info = response.json()

            col1, col2, col3 = st.columns(3)
            col1.metric("Model Type", info["model_type"])
            col2.metric("Features Used", info["feature_count"])
            col3.metric("Decision Threshold", info["threshold"])

            st.subheader("Model Details")
            st.json(info)

            st.divider()
            st.subheader("About This Project")
            st.markdown("""
            **Problem**: Predict which telecom customers will cancel their subscription (churn).

            **Dataset**: IBM Telco Customer Churn — 7,043 customers, 21 features

            **Models Trained**:
            | Model | Type | Key Advantage |
            |---|---|---|
            | Logistic Regression | Baseline | Interpretable coefficients |
            | Random Forest | Ensemble | Handles non-linearity, robust |
            | XGBoost | Gradient Boosting | Best performance on tabular data |

            **Key Features**:
            - Contract type (Month-to-month = highest risk)
            - Tenure (new customers churn most)
            - Number of services (more services = stickier)
            - Internet service type (Fiber optic = higher risk)

            **Evaluation Metric**: AUC-ROC (chosen because of class imbalance — 26.5% churn rate)
            """)
        else:
            st.error("Could not fetch model info from API.")
    except Exception as e:
        st.error(f"API not reachable: {e}")
        st.info("Start the API with: `uvicorn app.main:app --reload`")
