import streamlit as st
import pickle
import pandas as pd

# Load model
with open("bikerental.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🚲 Bike Rental Prediction")

st.write("Provide input values for prediction")

# Get required feature names from model
feature_names = model.feature_names_in_

input_data = {}

for feature in feature_names:
    input_data[feature] = st.number_input(f"{feature}", value=0.0)

# Convert to DataFrame (CORRECT format)
input_df = pd.DataFrame([input_data])

st.write("Input Data")
st.dataframe(input_df)

if st.button("Predict"):
    prediction = model.predict(input_df)
    st.success(f"Predicted Bike Rentals: {int(prediction[0])}")
