import streamlit as st
import pandas as pd
import pickle

# Load model and scaler
with open("loan_approval_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)


# Title
st.title("🏦 Loan Eligibility Prediction")
st.write("Enter applicant details to predict loan approval status")


# Input fields

no_of_dependents = st.number_input(
    "Number of Dependents",
    min_value=0,
    max_value=10,
    value=2
)

education = st.selectbox(
    "Education",
    options=[0, 1],
    format_func=lambda x: "Not Graduate" if x == 0 else "Graduate"
)

self_employed = st.selectbox(
    "Self Employed",
    options=[0, 1],
    format_func=lambda x: "No" if x == 0 else "Yes"
)

income_annum = st.number_input(
    "Annual Income",
    value=5000000
)

loan_amount = st.number_input(
    "Loan Amount",
    value=15000000
)

loan_term = st.number_input(
    "Loan Term (months)",
    value=360
)

cibil_score = st.number_input(
    "CIBIL Score",
    value=750
)

residential_assets_value = st.number_input(
    "Residential Asset Value",
    value=3000000
)

commercial_assets_value = st.number_input(
    "Commercial Asset Value",
    value=1000000
)

luxury_assets_value = st.number_input(
    "Luxury Asset Value",
    value=500000
)

bank_asset_value = st.number_input(
    "Bank Asset Value",
    value=2000000
)


# Prediction

if st.button("Predict Loan Status"):

    input_data = pd.DataFrame([{
        "no_of_dependents": no_of_dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value
    }])


    # Same order as training
    input_data = input_data[
        [
            "no_of_dependents",
            "education",
            "self_employed",
            "income_annum",
            "loan_amount",
            "loan_term",
            "cibil_score",
            "residential_assets_value",
            "commercial_assets_value",
            "luxury_assets_value",
            "bank_asset_value"
        ]
    ]


    # Scaling
    input_scaled = scaler.transform(input_data)


    # Prediction
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)


    if prediction[0] == 0:
        st.success("Loan Approved ✅")
    else:
        st.error("Loan Rejected ❌")


    st.write(
        "Approval Probability:",
        round(probability[0][0] * 100, 2),
        "%"
    )

    st.write(
        "Rejection Probability:",
        round(probability[0][1] * 100, 2),
        "%"
    )