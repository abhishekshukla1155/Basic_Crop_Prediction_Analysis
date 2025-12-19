import pickle
import pandas as pd

with open("../ml/model.pkl", "rb") as f:
    rf_model = pickle.load(f)

with open("../ml/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)
    
with open("../ml/stack_model.pkl", "rb") as f:
    stack_model = pickle.load(f)
    
def predict_crop(model_name, sample):
    
    data = pd.DataFrame([sample])
    
    if model_name == "rf":
        model = rf_model
        
    elif model_name == "stack":
        model = stack_model

    else:
        raise ValueError("Invalid model selected")
    
    if hasattr(model, "feature_name_in_"):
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

result = predict_crop(selected_model, sample)

print("\n--------------------------------")
print(f"🌱 Recommended Crop: {result}")
print("--------------------------------")