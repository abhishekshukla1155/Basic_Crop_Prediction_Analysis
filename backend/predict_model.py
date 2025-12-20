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
    
    if hasattr(rf_model, "feature_names_in_"):
        data = data[rf_model.feature_names_in_]
        
    if model_name == "rf":
        model = rf_model
        
    elif model_name == "stack":
        model = stack_model

    else:
        raise ValueError("Invalid model name")
    
    prediction = model.predict(data)
    crop = le.inverse_transform(prediction)[0]
    
    return crop

sample = {
    "N": 80,
    "P": 40,
    "K": 45,
    "temperature": 25,
    "humidity": 85,
    "ph": 6.5,
    "rainfall": 200,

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

selected_model = "rf"

result = predict_crop(selected_model, sample)

print(f"\nModel Used: {selected_model.upper()}")
print("Recommended Crop:", result)
# gii