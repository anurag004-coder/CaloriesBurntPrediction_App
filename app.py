from pathlib import Path
import joblib

import numpy as np
import pandas as pd
import streamlit as st


FEATURE_COLUMNS = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
]

MODEL_PATH = Path(__file__).with_name("calories_model.joblib")


st.set_page_config(
    page_title="Calories Burnt Prediction",
    page_icon="cal",
    layout="wide",
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(
            "Model artifact calories_model.joblib not found. Run train_model.py first."
        )
        st.stop()

    # Security notice: joblib deserializes Python objects; load only trusted artifacts.
    return joblib.load(MODEL_PATH)


model = load_model()

st.sidebar.title("Calories Burnt Predictor")
st.sidebar.markdown("---")
st.sidebar.info(
    "Predict calories burnt during exercise using an XGBoost regression model.")
st.sidebar.markdown("### Model")
st.sidebar.success("XGBoost Regressor loaded")

st.title("Calories Burnt Prediction App")
st.write("Enter your exercise details below to estimate calories burnt.")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", min_value=10, max_value=100, value=25)
    height = st.number_input(
        "Height (cm)", min_value=100, max_value=250, value=170)
    weight = st.number_input(
        "Weight (kg)", min_value=20, max_value=250, value=70)

with col2:
    duration = st.number_input(
        "Exercise Duration (minutes)", min_value=1, max_value=300, value=30)
    heart_rate = st.number_input(
        "Heart Rate", min_value=40, max_value=220, value=90)
    body_temp = st.number_input(
        "Body Temperature (C)", min_value=35.0, max_value=45.0, value=37.0)

height_m = height / 100
bmi = weight / (height_m**2)

if bmi < 18.5:
    bmi_status = "Underweight"
elif bmi < 25:
    bmi_status = "Normal"
elif bmi < 30:
    bmi_status = "Overweight"
else:
    bmi_status = "Obese"

st.subheader("BMI Information")
st.metric("BMI", f"{bmi:.2f}")
st.info(f"BMI Category: {bmi_status}")

valid_input = True

if body_temp > 42:
    st.error("Body temperature seems unrealistic.")
    valid_input = False

if heart_rate < 50 and duration > 120:
    st.warning("Heart rate appears unusually low for a long workout.")

if st.button("Predict Calories Burnt", type="primary") and valid_input:
    gender_value = 0 if gender == "Male" else 1

    input_data = pd.DataFrame(
        [[gender_value, age, height, weight, duration, heart_rate, body_temp]],
        columns=FEATURE_COLUMNS,
    )

    prediction = float(model.predict(input_data)[0])

    st.success("Prediction successful.")
    st.subheader("Predicted Calories Burnt")
    st.metric("Calories Burnt", f"{prediction:.2f} kcal")

    if prediction < 150:
        category = "Low Activity"
        tip = "Consider increasing workout duration."
    elif prediction < 400:
        category = "Moderate Activity"
        tip = "Great workout balance."
    else:
        category = "High Activity"
        tip = "Stay hydrated and recover properly."

    st.subheader("Activity Level")
    st.write(category)
    st.info(tip)
    st.progress(min(int(prediction / 5), 100))

    summary_df = pd.DataFrame(
        {
            "Feature": [
                "Gender",
                "Age",
                "Height",
                "Weight",
                "Duration",
                "Heart Rate",
                "Body Temperature",
                "BMI",
            ],
            "Value": [
                gender,
                age,
                height,
                weight,
                duration,
                heart_rate,
                body_temp,
                round(bmi, 2),
            ],
        }
    )

    st.subheader("Input Summary")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    chart_df = pd.DataFrame(
        {
            "Metric": ["Age", "Weight", "Duration", "Heart Rate"],
            "Value": [age, weight, duration, heart_rate],
        }
    )

    st.subheader("Exercise Metrics")
    st.bar_chart(chart_df.set_index("Metric"))

    report = f"""
CALORIES BURNT REPORT
=====================

Gender: {gender}
Age: {age}
Height: {height} cm
Weight: {weight} kg

BMI: {bmi:.2f}
BMI Category: {bmi_status}

Duration: {duration} min
Heart Rate: {heart_rate}
Body Temperature: {body_temp} C

Predicted Calories Burnt:
{prediction:.2f} kcal

Activity Level:
{category}
"""

    st.download_button(
        label="Download Report",
        data=report,
        file_name="calories_report.txt",
        mime="text/plain",
    )

st.markdown("---")
st.caption("Built with Python, Streamlit, Pandas, NumPy, and XGBoost.")
