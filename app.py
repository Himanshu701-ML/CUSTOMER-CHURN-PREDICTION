import streamlit as st
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# -------------------- Page setup --------------------
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "xgboost.pkl"
SCALER_PATH = BASE_DIR / "scaler_xgboost.pkl"
COLUMNS_PATH = BASE_DIR / "columns_xgboost.pkl"

SCALED_COLUMNS = [
    "tenure",
    "monthlycharges_to_tenure_ratio",
    "exactly_monthly_tenure",
    "MonthlyCharges",
    "TotalCharges",
]

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    columns = list(joblib.load(COLUMNS_PATH))
    return model, scaler, columns

try:
    model, scaler, feature_columns = load_artifacts()
except Exception as exc:
    st.error("The model files could not be loaded. Check that all three .pkl files are in the same folder as app.py.")
    st.exception(exc)
    st.stop()

st.title("📊 Telecom Customer Churn Predictor")
st.write(
    "Enter the customer's account and service details. "
    "The trained XGBoost model will estimate whether the customer is likely to churn."
)

with st.expander("How this prediction works"):
    st.write(
        "The app applies the same binary encoding, one-hot encoding, feature engineering, "
        "feature ordering, and StandardScaler transformation used in the training notebook."
    )
    st.caption("The customerID and MultipleLines columns were removed during model training, so they are not model inputs.")

# -------------------- Customer input form --------------------
with st.form("customer_details"):
    st.subheader("Customer profile")
    a, b, c = st.columns(3)

    with a:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Has partner?", ["No", "Yes"])
        dependents = st.selectbox("Has dependents?", ["No", "Yes"])

    with b:
        tenure = st.number_input("Tenure (months)", min_value=1, max_value=72, value=12, step=1)
        phone_service = st.selectbox("Phone service", ["Yes", "No"])
        internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    with c:
        paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input(
            "Monthly charges ($)", min_value=0.0, max_value=150.0, value=70.0, step=1.0
        )
        total_charges = st.number_input(
            "Total charges ($)", min_value=0.0, max_value=12000.0, value=840.0, step=10.0
        )

    st.subheader("Additional services")
    d, e = st.columns(2)
    with d:
        online_security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
    with e:
        tech_support = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])

    submitted = st.form_submit_button("Predict customer churn", type="primary", use_container_width=True)

# -------------------- Prediction --------------------
if submitted:
    if monthly_charges <= 0:
        st.error("Monthly charges must be greater than zero so the engineered feature can be calculated.")
        st.stop()

    # Same binary mapping as the notebook:
    # Female -> 1, Male -> 0; Yes -> 1, No -> 0;
    # No internet service -> 0.
    binary_map = {
        "Female": 1.0,
        "Male": 0.0,
        "Yes": 1.0,
        "No": 0.0,
        "No internet service": 0.0,
    }

    row = {
        "gender": binary_map[gender],
        "SeniorCitizen": binary_map[senior_citizen],
        "Partner": binary_map[partner],
        "Dependents": binary_map[dependents],
        "tenure": float(tenure),
        "PhoneService": binary_map[phone_service],
        "OnlineSecurity": binary_map[online_security],
        "OnlineBackup": binary_map[online_backup],
        "DeviceProtection": binary_map[device_protection],
        "TechSupport": binary_map[tech_support],
        "StreamingTV": binary_map[streaming_tv],
        "StreamingMovies": binary_map[streaming_movies],
        "PaperlessBilling": binary_map[paperless_billing],
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),

        # One-hot columns created by pd.get_dummies() in the notebook.
        "InternetService_DSL": float(internet_service == "DSL"),
        "InternetService_Fiber optic": float(internet_service == "Fiber optic"),
        "InternetService_No": float(internet_service == "No"),
        "Contract_Month-to-month": float(contract == "Month-to-month"),
        "Contract_One year": float(contract == "One year"),
        "Contract_Two year": float(contract == "Two year"),
        "PaymentMethod_Bank transfer (automatic)": float(payment_method == "Bank transfer (automatic)"),
        "PaymentMethod_Credit card (automatic)": float(payment_method == "Credit card (automatic)"),
        "PaymentMethod_Electronic check": float(payment_method == "Electronic check"),
        "PaymentMethod_Mailed check": float(payment_method == "Mailed check"),
    }

    # Feature engineering exactly as in the training notebook.
    row["monthlycharges_to_tenure_ratio"] = row["MonthlyCharges"] / row["tenure"]
    row["exactly_monthly_tenure"] = row["TotalCharges"] / row["MonthlyCharges"]

    input_df = pd.DataFrame([row])

    # Ensure exact training-time feature names and order.
    missing = [col for col in feature_columns if col not in input_df.columns]
    if missing:
        st.error(f"Input construction is missing model features: {missing}")
        st.stop()

    input_df = input_df.reindex(columns=feature_columns)

    # Scale only the five numeric columns used to fit the saved scaler.
    input_df.loc[:, SCALED_COLUMNS] = scaler.transform(input_df[SCALED_COLUMNS])

    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    class_labels = list(model.classes_)
    churn_probability = float(probabilities[class_labels.index(1)]) if 1 in class_labels else 0.0
    no_churn_probability = float(probabilities[class_labels.index(0)]) if 0 in class_labels else 0.0

    st.divider()
    st.subheader("Prediction result")
    left, right = st.columns(2)
    with left:
        st.metric("Churn probability", f"{churn_probability:.1%}")
    with right:
        st.metric("No-churn probability", f"{no_churn_probability:.1%}")

    if prediction == 1:
        st.error("⚠️ The model predicts that this customer is likely to churn.")
    else:
        st.success("✅ The model predicts that this customer is unlikely to churn.")

    st.caption("This is a model prediction, not a guarantee of customer behaviour.")
