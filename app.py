import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="ED 4-Hour Breach Predictor", layout="centered")
st.title("Emergency Department 4-Hour Breach Risk Predictor")
st.write("Enter patient arrival and triage vital signs below to estimate the probability of breaching the 4-hour operational target.")

@st.cache_resource
def load_model():
    return joblib.load("rf_ed_model.joblib")

bundle = load_model()
rf_model = bundle["model"]
train_cols = bundle["columns"]

with st.form("triage_form"):
    col1, col2 = st.columns(2)
    with col1:
        acuity = st.selectbox("Triage Acuity (1 = Critical, 5 = Minor)", [1, 2, 3, 4, 5], index=2)
        arrival_hour = st.slider("Arrival Hour (0–23)", 0, 23, 14)
        transport = st.selectbox("Arrival Transport", ["WALK IN", "AMBULANCE", "HELICOPTER", "OTHER", "UNKNOWN"])
        temperature = st.number_input("Temperature (°F)", min_value=90.0, max_value=108.0, value=98.6, step=0.1)
        heartrate = st.number_input("Heart Rate (bpm)", min_value=25, max_value=250, value=85)
    with col2:
        resprate = st.number_input("Respiratory Rate (breaths/min)", min_value=4, max_value=60, value=18)
        o2sat = st.number_input("Oxygen Saturation (%)", min_value=50, max_value=100, value=98)
        sbp = st.number_input("Systolic BP (mmHg)", min_value=40, max_value=280, value=120)
        dbp = st.number_input("Diastolic BP (mmHg)", min_value=20, max_value=180, value=80)

    submitted = st.form_submit_button("Predict Breach Risk")

if submitted:
    patient = pd.DataFrame([{
        "acuity": acuity,
        "arrival_hour": arrival_hour,
        "temperature": temperature,
        "heartrate": heartrate,
        "resprate": resprate,
        "o2sat": o2sat,
        "sbp": sbp,
        "dbp": dbp,
        "arrival_transport": transport
    }])

    encoded = pd.get_dummies(patient, columns=["arrival_transport"])
    encoded = encoded.reindex(columns=train_cols, fill_value=0)

    prob = rf_model.predict_proba(encoded)[0][1] * 100

    st.subheader("Prediction Result")
    if prob >= 50.0:
        st.error(f"HIGH RISK (4-Hour Breach Likely) — Breach Probability: {prob:.1f}%")
    else:
        st.success(f"LOW RISK (Within 4-Hour Target) — Breach Probability: {prob:.1f}%")