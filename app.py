import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

# Load trained model
model = joblib.load("best_model.pkl")

# Title
st.title("🏦 Loan Approval Prediction")

st.write(
    "Enter applicant details to predict loan approval status."
)

st.info("Educational ML demonstration only.")

# Input section
st.subheader("Applicant Information")

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    married = st.selectbox(
        "Married",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["0", "1", "2", "3+"]
    )

    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

    self_employed = st.selectbox(
        "Self Employed",
        ["Yes", "No"]
    )

    property_area = st.selectbox(
        "Property Area",
        ["Urban", "Rural", "Semiurban"]
    )

with col2:

    applicant_income = st.number_input(
        "Applicant Income",
        min_value=0,
        value=5000
    )

    coapplicant_income = st.number_input(
        "Coapplicant Income",
        min_value=0,
        value=2000
    )

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=1,
        value=150
    )

    loan_term = st.selectbox(
        "Loan Amount Term (Months)",
        [12, 24, 36, 60, 84, 120, 180, 240, 300, 360, 480],
        index=9
    )

    credit_history = st.selectbox(
        "Credit History",
        [1.0, 0.0],
        format_func=lambda x: "Good" if x == 1 else "Poor"
    )

# Prediction button
if st.button("Predict Loan Status", type="primary"):

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(
        input_data
    )[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Predicted Loan Status: Approved")
    else:
        st.error("Predicted Loan Status: Rejected")

    st.metric(
        "Estimated Approval Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

st.divider()

st.caption(
    "Machine Learning Project | Department of AI & DS"
)