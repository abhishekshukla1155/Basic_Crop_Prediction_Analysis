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

# Data Preprocessing: Outlier Removal using IQR Method
print("\n🔍 Data Preprocessing: Outlier Removal")
print("--------------------------------")

# Store original shape
original_shape = crop.shape[0]

# Identify numeric columns (exclude label column if it exists)
numeric_columns = crop.select_dtypes(include=[np.number]).columns.tolist()
if 'label' in numeric_columns:
    numeric_columns.remove('label')

print(f"📊 Analyzing {len(numeric_columns)} numeric columns for outliers...")

# Create a mask to track rows to keep (initially all True)
mask = pd.Series([True] * len(crop), index=crop.index)

# Apply IQR method to each numeric column
outliers_removed = {}
for col in numeric_columns:
    Q1 = crop[col].quantile(0.25)
    Q3 = crop[col].quantile(0.75)
    IQR = Q3 - Q1
    
    # Skip columns with zero IQR (constant values - no outliers possible)
    if IQR == 0:
        continue
    
    # Define outlier bounds
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Count outliers in this column
    col_outliers = ((crop[col] < lower_bound) | (crop[col] > upper_bound)).sum()
    
    if col_outliers > 0:
        outliers_removed[col] = col_outliers
        # Update mask: remove rows that are outliers in this column
        mask = mask & (crop[col] >= lower_bound) & (crop[col] <= upper_bound)

# Remove outliers
crop_cleaned = crop[mask].copy()
rows_removed = original_shape - crop_cleaned.shape[0]

# Additional validation: Remove any rows with invalid values (NaN, inf)
invalid_mask = (crop_cleaned.isna().any(axis=1) | 
                crop_cleaned.isin([np.inf, -np.inf]).any(axis=1))
if invalid_mask.any():
    invalid_count = invalid_mask.sum()
    crop_cleaned = crop_cleaned[~invalid_mask].copy()
    rows_removed += invalid_count
    print(f"⚠️  Additional invalid values removed: {invalid_count} rows")

print(f"✅ Total rows removed: {rows_removed} rows ({rows_removed/original_shape*100:.2f}% of data)")
if outliers_removed:
    print("\n📋 Outliers by column:")
    for col, count in outliers_removed.items():
        print(f"   - {col}: {count} outliers")
print(f"📊 Remaining data: {crop_cleaned.shape[0]} rows")

# Final validation: Ensure no invalid values remain
has_nan = crop_cleaned.isna().any().any()
has_inf = crop_cleaned.isin([np.inf, -np.inf]).any().any()
assert not (has_nan or has_inf), "Invalid values still present!"
print("✅ Data validation passed: No invalid or extreme values remain")
print("--------------------------------")

# Use cleaned data
crop = crop_cleaned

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


