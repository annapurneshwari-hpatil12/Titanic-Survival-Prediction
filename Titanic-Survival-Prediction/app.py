
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Application title
st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to predict survival.")

# Load model only once
@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "model.joblib"

    if not model_path.is_file():
        raise FileNotFoundError("Model file not found.")

    return joblib.load(model_path)

try:
    model = load_model()
except Exception:
    st.error("Unable to load the model. Please check model.joblib.")
    st.stop()

# Input section
st.subheader("Passenger Information")

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3],
    index=2
)

sex = st.selectbox(
    "Gender",
    ["male", "female"]
)

age = st.slider(
    "Age",
    min_value=1,
    max_value=80,
    value=25
)

fare = st.slider(
    "Ticket Fare",
    min_value=0.0,
    max_value=550.0,
    value=32.0,
    step=0.5
)

# Prediction button
if st.button("Predict Survival", use_container_width=True):

    try:
        input_data = pd.DataFrame([{
            "pclass": pclass,
            "sex": sex,
            "age": age,
            "fare": fare
        }])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        survival_probability = probabilities[
            list(model.classes_).index(1)
        ] * 100

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("The passenger is predicted to SURVIVE!")
        else:
            st.error("The passenger is predicted NOT TO SURVIVE.")

        st.metric(
            "Survival Probability",
            f"{survival_probability:.2f}%"
        )

        st.progress(int(round(survival_probability)))

    except Exception:
        st.error("Prediction failed. Please check your inputs.")

st.divider()

st.caption(
    "Educational machine learning project using a Decision Tree "
    "Classifier trained on Titanic passenger data. "
    "Predictions are for educational purposes only."
)
