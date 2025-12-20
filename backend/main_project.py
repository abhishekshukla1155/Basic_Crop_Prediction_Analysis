import pickle
import pandas as pd

with open("../ml/model.pkl", "rb") as f:
    rf_model = pickle.load(f)

with open("../ml/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)
    
with open("../ml/stack_model.pkl", "rb") as f:
    stack_model = pickle.load(f)

def add_engineered_features(sample):
    """Add engineered features to the sample dictionary"""
    sample = sample.copy()
    
    # Add engineered features
    sample["rainfall_intensity"] = sample["rainfall"] / 10
    sample["temperature_category"] = 1 if sample["temperature"] < 20 else (2 if sample["temperature"] < 30 else 3)
    sample["humidity_category"] = 1 if sample["humidity"] < 40 else (2 if sample["humidity"] < 70 else 3)
    
    return sample
    
def predict_crop(model_name, sample):
    # Add engineered features
    sample = add_engineered_features(sample)
    
    data = pd.DataFrame([sample])
    
    if model_name == "rf":
        model = rf_model
        
    elif model_name == "stack":
        model = stack_model

    else:
        raise ValueError("Invalid model selected")
    
    # Ensure feature order matches training
    if hasattr(model, "feature_names_in_"):
        data = data[model.feature_names_in_]
        
    prediction = model.predict(data)
    crop = le.inverse_transform(prediction)[0]
    
    return crop

print("\n🌾 CROP PREDICTION SYSTEM 🌾")
print("--------------------------------")

print("\nSelect a model:")
print("1. Random Forest")
print("2. Stacking Model (LR + DT + SVM)")

choice = input("\nEnter choice (1 or 2): ")

if choice == "1":
    selected_model = "rf"
    
elif choice == "2":
    selected_model = "stack"
    
else:
    print("❌ Invalid choice. Using Random Forest by default.")
    selected_model = "rf"
    
print("\nYou selected:", "Random Forest" if selected_model == "rf" else "Stacking Model")

print("\nEnter input values:\n")

N = float(input("Nitrogen (N): "))
P = float(input("Phosphorus (P): "))
K = float(input("Potassium (K): "))
temperature = float(input("Temperature (°C): "))
humidity = float(input("Humidity (%): "))
ph = float(input("pH value: "))
rainfall = float(input("Rainfall (mm): "))

sample = {
    "N": N,
    "P": P,
    "K": K,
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

# Show engineered features before prediction
sample_with_features = add_engineered_features(sample)
print("\n📊 Engineered Features Added:")
print("--------------------------------")
print(f"  🌧️  Rainfall Intensity: {sample_with_features['rainfall_intensity']:.2f} (rainfall/10)")
temp_cat = sample_with_features['temperature_category']
temp_label = "Cold (<20°C)" if temp_cat == 1 else ("Moderate (20-30°C)" if temp_cat == 2 else "Hot (≥30°C)")
print(f"  🌡️  Temperature Category: {temp_cat} - {temp_label}")
humidity_cat = sample_with_features['humidity_category']
humidity_label = "Dry (<40%)" if humidity_cat == 1 else ("Moderate (40-70%)" if humidity_cat == 2 else "Humid (≥70%)")
print(f"  💧 Humidity Category: {humidity_cat} - {humidity_label}")
print("--------------------------------")

result = predict_crop(selected_model, sample)

print("\n--------------------------------")
print(f"🌱 Recommended Crop: {result}")
print("--------------------------------")