import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("model.pkl")

# Page settings
st.set_page_config(
    page_title="Energy Prediction App",
    layout="centered"
)

# Title
st.title("⚡ Appliances Energy Prediction⚡")
st.write("Predict home energy consumption using Machine Learning")

# Inputs
lights = st.number_input("Lights (Wh)", value=20)

T1 = st.number_input("Kitchen Temperature (T1)", value=20.0)
RH1 = st.number_input("Kitchen Humidity (RH_1)", value=45.0)

T2 = st.number_input("Living Room Temperature (T2)", value=20.0)
RH2 = st.number_input("Living Room Humidity (RH_2)", value=45.0)

T3 = st.number_input("Laundry Room Temperature (T3)", value=20.0)
RH3 = st.number_input("Laundry Room Humidity (RH_3)", value=45.0)

T_out = st.number_input("Outside Temperature", value=10.0)
RH_out = st.number_input("Outside Humidity", value=80.0)

hour = st.slider("Hour", 0, 23, 12)
month = st.slider("Month", 1, 12, 6)

# Prediction
if st.button("⚡ Predict Energy"):

    features = np.array([
        [
            lights,
            T1, RH1,
            T2, RH2,
            T3, RH3,
            T_out, RH_out,
            hour, month
        ]
    ])

    prediction = model.predict(features)

    st.success(
        f"⚡ Predicted Energy Consumption: {prediction[0]:.2f} Wh"
    )