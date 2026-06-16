import streamlit as st
import joblib
import os

st.title("Customer Churn Prediction")

# Load Model
try:
    model_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "models",
        "churn_model.pkl"
    )

    model = joblib.load(model_path)

    st.success("Model Loaded Successfully!")

except Exception as e:
    st.error(f"Error loading model: {e}")

# User Inputs

tenure = st.slider(
    "Tenure (Months)",
    0,
    72,
    12
)

monthly_charges = st.number_input(
    "Monthly Charges",
    value=70.0
)

total_charges = st.number_input(
    "Total Charges",
    value=1000.0
)

if st.button("Predict"):

    st.write("Tenure:", tenure)
    st.write("Monthly Charges:", monthly_charges)
    st.write("Total Charges:", total_charges)

    st.success(
        "Prediction module will be connected next."
    )