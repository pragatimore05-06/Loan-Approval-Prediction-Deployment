import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="LoanLens | Intelligence Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= CUSTOM CSS =================

st.markdown("""
<style>

/* Remove default top bar */
header[data-testid="stHeader"] {
    background: transparent;
    height: 0;
}

[data-testid="stToolbar"] {
    display: none;
}

footer {
    visibility: hidden;
}

/* Main background */
.stApp {
    background: #f1f5f9;
    color: #17243b;
}

/* Full width layout */
.block-container {
    max-width: 100%;
    padding: 1.5rem 2.5rem 2rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #0f172a, #172554, #1e3a8a
    );
}

[data-testid="stSidebar"] * {
    color: #ffffff;
}

/* Brand */
.brand {
    font-size: 30px;
    font-weight: 800;
    color: white;
    letter-spacing: 1px;
}

.brand-sub {
    color: #93c5fd;
    font-size: 13px;
    margin-bottom: 25px;
}

/* Hero header */
.hero {
    background: linear-gradient(
        120deg, #0f172a 0%,
        #1e40af 55%, #0891b2 100%
    );
    padding: 32px 38px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 22px rgba(30,64,175,0.18);
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin: 8px 0;
}

.hero p {
    color: #dbeafe;
    font-size: 16px;
    margin: 0;
}

.hero-tag {
    color: #93c5fd;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: bold;
}

/* Form container */
[data-testid="stForm"] {
    background: #ffffff;
    border: 1px solid #dce4ef;
    border-radius: 20px;
    padding: 26px;
    box-shadow: 0 5px 20px rgba(15,23,42,0.06);
}

/* Section headings */
.section-title {
    font-size: 23px;
    font-weight: 750;
    color: #1e3a8a;
    margin-bottom: 5px;
}

.section-desc {
    font-size: 14px;
    color: #64748b;
    margin-bottom: 20px;
}

/* Input labels */
[data-testid="stWidgetLabel"] p {
    color: #334155 !important;
    font-weight: 600;
    font-size: 14px;
}

/* Input boxes */
[data-baseweb="select"] > div {
    background-color: #f8fafc !important;
    color: #17243b !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
}

[data-testid="stNumberInput"] input {
    background: #f8fafc !important;
    color: #17243b !important;
    border-radius: 8px;
}

/* Prediction button */
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(
        90deg, #2563eb, #0891b2
    ) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px;
    height: 52px;
    font-size: 17px;
    font-weight: bold;
    transition: 0.2s;
}

[data-testid="stFormSubmitButton"] button:hover {
    box-shadow: 0 5px 15px rgba(37,99,235,0.3);
}

/* Metric cards */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #dce4ef;
    border-radius: 15px;
    padding: 18px;
    box-shadow: 0 3px 10px rgba(0,0,0,0.04);
}

/* Result cards */
.result-approved {
    background: linear-gradient(
        120deg, #dcfce7, #f0fdf4
    );
    border-left: 6px solid #16a34a;
    color: #166534;
    padding: 25px;
    border-radius: 15px;
    margin: 15px 0;
}

.result-rejected {
    background: linear-gradient(
        120deg, #fee2e2, #fff1f2
    );
    border-left: 6px solid #dc2626;
    color: #991b1b;
    padding: 25px;
    border-radius: 15px;
    margin: 15px 0;
}

.result-approved h2,
.result-rejected h2 {
    color: inherit;
    margin: 5px 0;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# ================= LOAD MODEL =================

@st.cache_resource
def load_model():
    path = Path(__file__).parent / "best_model.pkl"
    return joblib.load(path)

try:
    model = load_model()
except Exception as e:
    st.error("Unable to load the trained model.")
    st.exception(e)
    st.stop()

# ================= SIDEBAR =================

with st.sidebar:

    st.markdown("""
    <div class="brand">🏦 LoanLens</div>
    <div class="brand-sub">
        ML INTELLIGENCE PLATFORM
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### 📊 Dashboard")
    st.markdown("• Loan Prediction")
    st.markdown("• Applicant Analysis")
    st.markdown("• Probability Estimation")

    st.divider()

    st.markdown("### 🤖 Model Information")

    st.write("**Model:**", type(model).__name__)

    st.write("**Status:** Ready")

    st.divider()

    st.markdown("### 📌 How to use")

    st.markdown("""
    1. Enter applicant details.
    2. Enter financial information.
    3. Select credit history.
    4. Click Predict Loan Status.
    5. View prediction results.
    """)

    st.divider()

    st.caption("Department of AI & DS")
    st.caption("Educational ML Project")

# ================= MAIN HEADER =================

st.markdown("""
<div class="hero">
    <div class="hero-tag">
        LOANLENS · MACHINE LEARNING DASHBOARD
    </div>
    <h1>Loan Approval Prediction</h1>
    <p>
        Intelligent loan status prediction using
        machine learning and financial analysis.
    </p>
</div>
""", unsafe_allow_html=True)

# ================= INPUT FORM =================

with st.form("loan_form"):

    st.markdown("""
    <div class="section-title">
        01 · Applicant Information
    </div>
    <div class="section-desc">
        Enter the personal details of the applicant.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        married = st.selectbox(
            "Married",
            ["Yes", "No"]
        )

    with c2:
        dependents = st.selectbox(
            "Dependents",
            ["0", "1", "2", "3+"]
        )

        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"]
        )

    with c3:
        self_employed = st.selectbox(
            "Self Employed",
            ["No", "Yes"]
        )

        property_area = st.selectbox(
            "Property Area",
            ["Urban", "Rural", "Semiurban"]
        )

    st.divider()

    # ================= FINANCIAL DETAILS =================

    st.markdown("""
    <div class="section-title">
        02 · Financial Information
    </div>
    <div class="section-desc">
        Provide income, loan and credit history details.
        Use the same units as the training dataset.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        applicant_income = st.number_input(
            "Applicant Income",
            min_value=0,
            value=5000,
            step=500
        )

        coapplicant_income = st.number_input(
            "Co-applicant Income",
            min_value=0,
            value=2000,
            step=500
        )

    with c2:
        loan_amount = st.number_input(
            "Loan Amount",
            min_value=1,
            value=150,
            step=10
        )

        loan_term = st.selectbox(
            "Loan Term (Months)",
            [12, 24, 36, 60, 84, 120,
             180, 240, 300, 360, 480],
            index=9
        )

    with c3:
        credit_history = st.selectbox(
            "Credit History",
            [1.0, 0.0],
            format_func=lambda x:
            "Good (1)" if x == 1 else "Poor (0)"
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Loan Status",
        use_container_width=True
    )

# ================= PREDICTION =================

if submitted:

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

    try:
        prediction = model.predict(input_data)[0]

        approval_index = list(model.classes_).index(1)

        probability = float(
            model.predict_proba(input_data)[0][approval_index]
        )

        st.markdown("""
        <div class="section-title">
            03 · Prediction Result
        </div>
        """, unsafe_allow_html=True)

        if prediction == 1:

            st.markdown("""
            <div class="result-approved">
                <h2>✓ Loan Approved</h2>
                <p>
                    The trained model predicts an
                    approved loan status.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-rejected">
                <h2>✕ Loan Rejected</h2>
                <p>
                    The trained model predicts a
                    rejected loan status.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # ================= SUMMARY CARDS =================

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Approval Probability",
            f"{probability * 100:.2f}%"
        )

        c2.metric(
            "Rejection Probability",
            f"{(1 - probability) * 100:.2f}%"
        )

        c3.metric(
            "Total Income",
            f"{applicant_income + coapplicant_income:,}"
        )

        c4.metric(
            "Loan Amount",
            f"{loan_amount:,}"
        )

        st.markdown("### Approval Probability")

        st.progress(
            probability,
            text=f"Estimated approval: {probability * 100:.2f}%"
        )

        with st.expander("📋 View Applicant Summary"):

            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:
        st.error("Prediction failed. Check model compatibility.")
        st.exception(e)

# ================= FOOTER =================

st.divider()

st.markdown("""
<div class="footer">
    <b>LoanLens | ML Intelligence Dashboard</b><br>
    Department of AI & DS · ZCOER, Pune<br>
    Educational demonstration only.
    Not for actual lending decisions.
</div>
""", unsafe_allow_html=True)
