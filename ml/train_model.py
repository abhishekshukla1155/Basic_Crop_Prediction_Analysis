import numpy as np
import pandas as pd

crop = pd.read_csv('/Users/abhishekshukla/Documents/UNI_PROJECT/CROP_PREDICTION_ANALYSIS/ml/Crop_recommendation.csv')
rain = pd.read_csv('/Users/abhishekshukla/Documents/UNI_PROJECT/CROP_PREDICTION_ANALYSIS/ml/rainfall.csv')
temp = pd.read_csv('/Users/abhishekshukla/Documents/UNI_PROJECT/CROP_PREDICTION_ANALYSIS/ml/temperature.csv')

annual_rain = rain["ANN"].mean()
winter_rain = rain["Jan-Feb"].mean()
pre_monsoon = rain["Mar-May"].mean()
monsoon = rain["Jun-Sep"].mean()
post_monsoon = rain["Oct-Dec"].mean()

annual_temp = temp["ANNUAL"].mean()
winter_temp = temp["JAN-FEB"].mean()
pre_may_temp = temp["MAR-MAY"].mean()
monsoon_temp = temp["JUN-SEP"].mean()
post_monsoon_temp = temp["OCT-DEC"].mean()

crop["annual_rain"] = annual_rain
crop["winter_rain"] = winter_rain
crop["pre_monsoon"] = pre_monsoon
crop["monsoon"] = monsoon
crop["post_monsoon"] = post_monsoon

crop["annual_temp"] = annual_temp
crop["winter_temp"] = winter_temp
crop["pre_may_temp"] = pre_may_temp
crop["monsoon_temp"] = monsoon_temp
crop["post_monsoon_temp"] = post_monsoon_temp

# Feature Engineering: Add new engineered features
crop["rainfall_intensity"] = crop["rainfall"] / 10
crop["temperature_category"] = crop["temperature"].apply(
    lambda x: 1 if x < 20 else (2 if x < 30 else 3)
)
crop["humidity_category"] = crop["humidity"].apply(
    lambda x: 1 if x < 40 else (2 if x < 70 else 3)
)

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
crop['label'] = le.fit_transform(crop['label'])

X = crop.drop("label", axis=1)
Y = crop["label"]

from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42)

from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(
    n_estimators=200,         
    max_depth=None,          
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",      
    random_state=42 
)
model.fit(X_train, Y_train)

from sklearn.metrics import accuracy_score

pred = model.predict(X_test)
accuracy = accuracy_score(Y_test, pred)
print("Training Completed")
print("Model Accuracy:", accuracy)

# Display engineered features info
print("\n📊 Engineered Features Added to Dataset:")
print("--------------------------------")
print(f"  🌧️  rainfall_intensity: rainfall / 10")
print(f"  🌡️  temperature_category: 1 (Cold <20°C), 2 (Moderate 20-30°C), 3 (Hot ≥30°C)")
print(f"  💧 humidity_category: 1 (Dry <40%), 2 (Moderate 40-70%), 3 (Humid ≥70%)")
print("--------------------------------")

import pickle

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
    
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)
    
print("Model saved successfully!")
print("\n📋 Total Features Used:", len(X_train.columns))
print("Features:", X_train.columns.tolist())


