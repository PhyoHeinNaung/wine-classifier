
import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

# Load trained model and scaler
model = tf.keras.models.load_model("wine_model.keras")
scaler = joblib.load("scaler.pkl")

st.set_page_config(
    page_title="Wine Classifier",
    page_icon="🍷",
    layout="centered"
)

st.title("🍷 Wine Classification")
st.write("Predict the wine class using a Neural Network.")

st.divider()

# Wine Features
feature_names = [
    "Alcohol",
    "Malic acid",
    "Ash",
    "Alcalinity of ash",
    "Magnesium",
    "Total phenols",
    "Flavanoids",
    "Nonflavanoid phenols",
    "Proanthocyanins",
    "Color intensity",
    "Hue",
    "OD280/OD315 of diluted wines",
    "Proline"
]

default_values = [
    14.23, 1.71, 2.43, 15.6, 127,
    2.80, 3.06, 0.28, 2.29, 5.64,
    1.04, 3.92, 1065
]

st.subheader("Enter Wine Information")

inputs = []

for i, feature in enumerate(feature_names):
    value = st.number_input(
        feature,
        value=float(default_values[i])
    )
    inputs.append(value)

st.divider()

if st.button("Predict Wine Class", type="primary"):

    new_wine = pd.DataFrame(
        [inputs],
        columns=feature_names
    )

    new_wine_scaled = scaler.transform(new_wine)

    prediction = model.predict(
        new_wine_scaled,
        verbose=0
    )

    predicted_class = np.argmax(
        prediction, axis=1
    )[0] + 1

    st.success(
        f"Predicted Wine Class: {predicted_class}"
    )

    st.subheader("Class Probabilities")

    for i, probability in enumerate(prediction[0]):
        st.write(f"Class {i+1}: {probability*100:.2f}%")
        st.progress(float(probability))
