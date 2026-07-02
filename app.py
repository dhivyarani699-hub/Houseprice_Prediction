import streamlit as st
import pandas as pd
import pickle

# -----------------------------
# Load Model and Scaler
# -----------------------------
with open("housing_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.set_page_config(page_title="Housing Price Prediction", page_icon="🏠")

st.title("🏠 California Housing Price Prediction")
st.write("Enter the housing details below.")

# -----------------------------
# User Inputs
# -----------------------------
longitude = st.number_input("Longitude", value=-122.23)
latitude = st.number_input("Latitude", value=37.88)
housing_median_age = st.number_input("Housing Median Age", min_value=1, value=30)
total_rooms = st.number_input("Total Rooms", min_value=1, value=2000)
total_bedrooms = st.number_input("Total Bedrooms", min_value=1, value=400)
population = st.number_input("Population", min_value=1, value=1000)
households = st.number_input("Households", min_value=1, value=350)
median_income = st.number_input("Median Income", min_value=0.0, value=4.5)

ocean = st.selectbox(
    "Ocean Proximity",
    [
        "<1H OCEAN",
        "INLAND",
        "ISLAND",
        "NEAR BAY",
        "NEAR OCEAN"
    ]
)

# -----------------------------
# One-Hot Encoding
# -----------------------------
input_data = {
    "longitude": longitude,
    "latitude": latitude,
    "housing_median_age": housing_median_age,
    "total_rooms": total_rooms,
    "total_bedrooms": total_bedrooms,
    "population": population,
    "households": households,
    "median_income": median_income,
    "ocean_proximity_INLAND": 0,
    "ocean_proximity_ISLAND": 0,
    "ocean_proximity_NEAR BAY": 0,
    "ocean_proximity_NEAR OCEAN": 0,
}

# Because drop_first=True,
# <1H OCEAN is the reference category.

if ocean == "INLAND":
    input_data["ocean_proximity_INLAND"] = 1
elif ocean == "ISLAND":
    input_data["ocean_proximity_ISLAND"] = 1
elif ocean == "NEAR BAY":
    input_data["ocean_proximity_NEAR BAY"] = 1
elif ocean == "NEAR OCEAN":
    input_data["ocean_proximity_NEAR OCEAN"] = 1

input_df = pd.DataFrame([input_data])

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict House Price"):

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)

    st.success(f"Predicted House Price: ${prediction[0]:,.2f}")
