import streamlit as st
import pandas as pd
import numpy as np
import pickle

with open("../ml/model.pkl", "rb") as f:
    rf_model = pickle.load(f)

with open("../ml/stack_model.pkl", "rb") as f:
    stack_model = pickle.load(f)

with open("../ml/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

def predict_crop(model_name, inputs):
    data = pd.DataFrame([inputs])


    if model_name == "Random Forest":
        model = rf_model
    else:
        model = stack_model

    if hasattr(model, "feature_names_in_"):
        data = data[model.feature_names_in_]

    pred = model.predict(data)
    crop = le.inverse_transform(pred)[0]
    return crop


st.set_page_config(
    page_title="Crop Recommendation System",
    layout="wide",
    page_icon="🌾",
)

st.sidebar.title("🌾 Navigation")
section = st.sidebar.radio(
    "Select Section",
    ["Predict Crop", "Model Comparison", "Project Info", "Dataset Overview"]
)

st.sidebar.markdown("---")
st.sidebar.write("Developed by: **Abhishek Shukla**")
st.sidebar.write("Department of Computer Science")


if section == "Predict Crop":
    st.title("🌱 Crop Recommendation System")
    st.markdown("### Enter soil & climate details to predict the best crop.")

    col1, col2 = st.columns(2)

    with col1:
        N = st.number_input("Nitrogen (N)", 0, 200, 50)
        P = st.number_input("Phosphorus (P)", 0, 200, 50)
        K = st.number_input("Potassium (K)", 0, 200, 50)
        temperature = st.number_input("Temperature (°C)", 0.0, 50.0, 25.0)

    with col2:
        humidity = st.number_input("Humidity (%)", 0.0, 100.0, 60.0)
        ph = st.number_input("pH Value", 0.0, 14.0, 6.5)
        rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0, 150.0)

        model_choice = st.selectbox(
            "Select Model",
            ["Random Forest", "Stacking Model (LR + DT + SVM)"]
        )

    inputs = {
        "N": N, "P": P, "K": K,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall,

        "annual_rain": 1200,
        "winter_rain": 40,
        "pre_monsoon": 120,
        "monsoon": 900,
        "post_monsoon": 150,

        "annual_temp": 24,
        "winter_temp": 19,
        "pre_may_temp": 26,
        "monsoon_temp": 27,
        "post_monsoon_temp": 22
    }

    if st.button("🔍 Predict Crop", use_container_width=True):
        crop = predict_crop(model_choice, inputs)
        st.success(f"### 🌾 Recommended Crop: **{crop.upper()}**")


elif section == "Model Comparison":
    st.title("📊 Model Accuracy Comparison")

    st.write("Comparison between Random Forest and Stacking Model:")

    df = pd.DataFrame({
        "Model": ["Logistic Regression", "Decision Tree", "SVM", "Stacking", "Random Forest"],
        "Accuracy": [0.96, 0.986, 0.968, 0.990, 0.993]
    })

    st.bar_chart(df.set_index("Model"))
    st.info("Random Forest performs the best overall, while Stacking closely follows.")

elif section == "Project Info":
    st.title("📘 Project Documentation")

    st.markdown("""
    ### 🔍 Project Overview
    This machine learning system predicts the best crop to grow based on soil nutrients and climate conditions.

    ### 🧠 Models Used
    - Logistic Regression  
    - Decision Tree  
    - Support Vector Machine  
    - Stacking Ensemble (LR + DT + SVM)  
    - Random Forest (Best Accuracy)

    ### 🚀 Output
    The system recommends the **most suitable crop** for any soil–weather combination.

    ### 👨‍💻 Developer
    **Abhishek Shukla**  
    UNI Project · Machine Learning  
    """)

elif section == "Dataset Overview":
    st.title("📁 Dataset Overview")

    st.write("Sample from Crop Recommendation Dataset:")

    df = pd.read_csv("../ml/Crop_recommendation.csv")
    st.dataframe(df.head(10))

    st.info("Dataset includes N, P, K, temperature, pH, humidity, rainfall, and crop label.")
