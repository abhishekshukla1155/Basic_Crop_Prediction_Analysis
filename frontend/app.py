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

def add_engineered_features(inputs):
    """Add engineered features to the inputs dictionary"""
    inputs = inputs.copy()
    
    # Add engineered features
    inputs["rainfall_intensity"] = inputs["rainfall"] / 10
    inputs["temperature_category"] = 1 if inputs["temperature"] < 20 else (2 if inputs["temperature"] < 30 else 3)
    inputs["humidity_category"] = 1 if inputs["humidity"] < 40 else (2 if inputs["humidity"] < 70 else 3)
    
    return inputs

def predict_crop(model_name, inputs):
    # Add engineered features
    inputs = add_engineered_features(inputs)
    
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

# Custom CSS for modern UI
st.markdown("""
    <style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .accuracy-card {
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 1rem 0;
    }
    .summary-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
        color: #2c3e50;
    }
    .summary-box h4 {
        color: #1a252f;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    .summary-box p {
        color: #34495e;
        margin: 0.5rem 0;
        line-height: 1.6;
    }
    .summary-box strong {
        color: #2c3e50;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

st.sidebar.title("🌾 Navigation")
section = st.sidebar.radio(
    "Select Section",
    ["Predict Crop", "Model Comparison", "Project Info", "Dataset Overview"]
)

st.sidebar.markdown("---")

# Model selection tracking in sidebar
if 'selected_model' not in st.session_state:
    st.session_state.selected_model = "Not Selected"

st.sidebar.markdown("### 📊 Model Status")
st.sidebar.info(f"**Model Selected:**\n{st.session_state.selected_model}")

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

    if st.button("🔍 Predict Crop", use_container_width=True, type="primary"):
        # Update session state for sidebar
        st.session_state.selected_model = model_choice
        
        # Show engineered features
        inputs_with_features = add_engineered_features(inputs)
        
        st.markdown("---")
        st.markdown("### 📊 Engineered Features")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "🌧️ Rainfall Intensity",
                f"{inputs_with_features['rainfall_intensity']:.2f}",
                help="Calculated as rainfall / 10"
            )
        
        temp_cat = inputs_with_features['temperature_category']
        temp_label = "Cold (<20°C)" if temp_cat == 1 else ("Moderate (20-30°C)" if temp_cat == 2 else "Hot (≥30°C)")
        with col2:
            st.metric(
                "🌡️ Temperature Category",
                f"{temp_cat}",
                help=temp_label
            )
        
        humidity_cat = inputs_with_features['humidity_category']
        humidity_label = "Dry (<40%)" if humidity_cat == 1 else ("Moderate (40-70%)" if humidity_cat == 2 else "Humid (≥70%)")
        with col3:
            st.metric(
                "💧 Humidity Category",
                f"{humidity_cat}",
                help=humidity_label
            )
        
        st.markdown("---")
        
        # Prediction
        crop = predict_crop(model_choice, inputs)
        
        # Prediction Result
        st.success(f"### 🌾 Recommended Crop: **{crop.upper()}**")
        
        # Summary Section
        st.markdown("---")
        st.markdown("### 📋 Prediction Summary")
        
        summary_col1, summary_col2 = st.columns(2)
        
        with summary_col1:
            st.markdown("""
            <div class="summary-box">
                <h4 style="color: #1a252f; margin-bottom: 1rem; font-weight: 600;">🌱 Input Parameters</h4>
                <p style="color: #34495e; margin: 0.5rem 0; line-height: 1.6;"><strong style="color: #2c3e50; font-weight: 600;">Soil Nutrients:</strong> N={}, P={}, K={}</p>
                <p style="color: #34495e; margin: 0.5rem 0; line-height: 1.6;"><strong style="color: #2c3e50; font-weight: 600;">Climate:</strong> Temp={}°C, Humidity={}%, pH={}</p>
                <p style="color: #34495e; margin: 0.5rem 0; line-height: 1.6;"><strong style="color: #2c3e50; font-weight: 600;">Rainfall:</strong> {} mm</p>
            </div>
            """.format(N, P, K, temperature, humidity, ph, rainfall), unsafe_allow_html=True)
        
        with summary_col2:
            st.markdown("""
            <div class="summary-box">
                <h4 style="color: #1a252f; margin-bottom: 1rem; font-weight: 600;">🤖 Model Information</h4>
                <p style="color: #34495e; margin: 0.5rem 0; line-height: 1.6;"><strong style="color: #2c3e50; font-weight: 600;">Model Used:</strong> {}</p>
                <p style="color: #34495e; margin: 0.5rem 0; line-height: 1.6;"><strong style="color: #2c3e50; font-weight: 600;">Prediction:</strong> {}</p>
                <p style="color: #34495e; margin: 0.5rem 0; line-height: 1.6;"><strong style="color: #2c3e50; font-weight: 600;">Features Analyzed:</strong> 20 features</p>
            </div>
            """.format(model_choice, crop.upper()), unsafe_allow_html=True)


elif section == "Model Comparison":
    st.title("📊 Model Accuracy Comparison")
    st.markdown("### Performance metrics for all trained models")

    # Model accuracy data
    models_data = {
        "Logistic Regression": {"accuracy": 0.96, "color": "#FF6B6B"},
        "Decision Tree": {"accuracy": 0.986, "color": "#4ECDC4"},
        "SVM": {"accuracy": 0.968, "color": "#45B7D1"},
        "Stacking": {"accuracy": 0.990, "color": "#FFA07A"},
        "Random Forest": {"accuracy": 0.993, "color": "#98D8C8"}
    }

    # Display colored cards for each model
    cols = st.columns(5)
    for idx, (model_name, data) in enumerate(models_data.items()):
        with cols[idx]:
            accuracy_pct = data["accuracy"] * 100
            st.markdown(f"""
            <div class="accuracy-card" style="background: linear-gradient(135deg, {data['color']}15 0%, {data['color']}30 100%); 
                                            border-left: 4px solid {data['color']};">
                <h4 style="margin: 0; color: {data['color']};">{model_name}</h4>
                <h2 style="margin: 0.5rem 0; color: {data['color']};">{accuracy_pct:.1f}%</h2>
                <p style="margin: 0; font-size: 0.85rem; color: #666;">Accuracy</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Bar chart
    df = pd.DataFrame({
        "Model": list(models_data.keys()),
        "Accuracy": [data["accuracy"] for data in models_data.values()]
    })

    st.bar_chart(df.set_index("Model"), height=400)
    
    # Best model highlight
    best_model = max(models_data.items(), key=lambda x: x[1]["accuracy"])
    st.success(f"🏆 **Best Model:** {best_model[0]} with {best_model[1]['accuracy']*100:.1f}% accuracy")
    
    st.info("💡 **Note:** Random Forest performs the best overall, while Stacking closely follows with 99.0% accuracy.")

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
