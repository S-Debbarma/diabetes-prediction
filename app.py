import streamlit as st
import pandas as pd
import joblib

model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")

st.title("Diabetes Prediction")
st.write("Enter patient details")

pregnancies = st.number_input("Pregnancies", 0, 20, 1)
glucose = st.number_input("Glucose", 40, 200, 120)
blood_pressure = st.number_input("Blood Pressure", 30, 130, 70)
skin_thickness = st.number_input("Skin Thickness", 5, 100, 20)
insulin = st.number_input("Insulin", 10, 500, 80)
bmi = st.number_input("BMI", 15.0, 60.0, 30.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
age = st.number_input("Age", 18, 90, 35)

if st.button("Predict"):
    values = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness,
                            insulin, bmi, dpf, age]], columns=feature_names)
    values_scaled = scaler.transform(values)
    prob = model.predict_proba(values_scaled)[0, 1]

    st.write(f"Predicted risk: {prob:.1%}")

    # Thresholds tuned on this Random Forest (see README): 0.30 catches 91% of diabetics
    if prob >= 0.60:
        st.error("High risk - doctor visit recommended.")
    elif prob >= 0.30:
        st.warning("Moderate risk - consider a checkup.")
    else:
        st.success("Low risk ")

    