import pandas as pd 
import numpy as np

from sklearn.metrics import accuracy_score


crop =pd.read_csv('/Users/abhishekshukla/Documents/UNI_PROJECT/CROP_PREDICTION_ANALYSIS/ml/Crop_recommendation.csv')

crop["annual_rain"] = 1200
crop["winter_rain"] = 40
crop["pre_monsoon"] = 120
crop["monsoon"] = 900
crop["post_monsoon"] = 150

crop["annual_temp"] = 24
crop["winter_temp"] = 19
crop["pre_may_temp"] = 26
crop["monsoon_temp"] = 27
crop["post_monsoon_temp"] = 22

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

from sklearn.preprocessing import LabelEncoder #

le = LabelEncoder()
crop["label"] = le.fit_transform(crop["label"])

X = crop.drop("label", axis=1)
Y = crop["label"]

from sklearn.model_selection import train_test_split #

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

from sklearn.linear_model import LogisticRegression  #
from sklearn.tree import DecisionTreeClassifier #
from sklearn.svm import SVC #

from sklearn.preprocessing import StandardScaler #

scaler = StandardScaler()

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

pipe_lr = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=42
        ))
    ],
    memory=None,
    verbose=False
)

print("\n===== GRID SEARCH: Logistic Regression =====")
lr_param_grid = {
    "lr__C": [0.5, 1.0, 2.0],
    "lr__penalty": ["l2"],
    "lr__solver": ["lbfgs"]
}
lr_search = GridSearchCV(
    estimator=pipe_lr,
    param_grid=lr_param_grid,
    cv=3,
    n_jobs=-1,
    verbose=0
)
lr_search.fit(X_train, Y_train)
print(f"Best LR params: {lr_search.best_params_}")
pipe_lr = lr_search.best_estimator_

pipe_svm = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("svm", SVC(
            probability=True,
            kernel="rbf",
            C=1.0,
            gamma="scale",
            random_state=42
        ))
    ],
    memory=None,
    verbose=False
)

print("\n===== GRID SEARCH: SVM =====")
svm_param_grid = {
    "svm__C": [0.5, 1.0, 2.0],
    "svm__gamma": ["scale", "auto"],
    "svm__kernel": ["rbf"]
}
svm_search = GridSearchCV(
    estimator=pipe_svm,
    param_grid=svm_param_grid,
    cv=3,
    n_jobs=-1,
    verbose=0
)
svm_search.fit(X_train, Y_train)
print(f"Best SVM params: {svm_search.best_params_}")
pipe_svm = svm_search.best_estimator_

model_dt = DecisionTreeClassifier(
    random_state=42,
    ccp_alpha=0.0
)

print("\n===== GRID SEARCH: Decision Tree =====")
dt_param_grid = {
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}
dt_search = GridSearchCV(
    estimator=model_dt,
    param_grid=dt_param_grid,
    cv=3,
    n_jobs=-1,
    verbose=0
)
dt_search.fit(X_train, Y_train)
print(f"Best DT params: {dt_search.best_params_}")
model_dt = dt_search.best_estimator_

final_lr = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            max_iter=5000,
            solver="saga",
            random_state=42
        ))
    ],
    memory=None,
    verbose=False
)

from sklearn.ensemble import RandomForestClassifier, StackingClassifier

stack_model = StackingClassifier(
    estimators=[
        ("lr", pipe_lr),
        ("dt", model_dt),
        ("svm", pipe_svm)
    ],
    final_estimator=final_lr,
    passthrough=False
)

pipe_lr.fit(X_train, Y_train)
model_dt.fit(X_train, Y_train)
pipe_svm.fit(X_train, Y_train)
stack_model.fit(X_train, Y_train)

print("\n===== GRID SEARCH: Random Forest =====")
rf_model = RandomForestClassifier(random_state=42)
rf_param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 20],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", "log2"]
}
rf_search = GridSearchCV(
    estimator=rf_model,
    param_grid=rf_param_grid,
    cv=3,
    n_jobs=-1,
    verbose=0
)
rf_search.fit(X_train, Y_train)
print(f"Best RF params: {rf_search.best_params_}")
rf_model = rf_search.best_estimator_
rf_model.fit(X_train, Y_train)

print("\n📊 Engineered Features Added to Dataset:")
print("--------------------------------")
print(f"  🌧️  rainfall_intensity: rainfall / 10")
print(f"  🌡️  temperature_category: 1 (Cold <20°C), 2 (Moderate 20-30°C), 3 (Hot ≥30°C)")
print(f"  💧 humidity_category: 1 (Dry <40%), 2 (Moderate 40-70%), 3 (Humid ≥70%)")
print(f"  📋 Total Features: {len(X_train.columns)}")
print("--------------------------------")

print("\n===== CLEAN MODEL ACCURACY COMPARISON =====")

acc_lr = accuracy_score(Y_test, pipe_lr.predict(X_test))
print(f"1. Logistic Regression Accuracy: {acc_lr}")

acc_dt = accuracy_score(Y_test, model_dt.predict(X_test))
print(f"2. Decision Tree Accuracy:       {acc_dt}")

acc_svm = accuracy_score(Y_test, pipe_svm.predict(X_test))
print(f"3. SVM Accuracy:                 {acc_svm}")

acc_stack = accuracy_score(Y_test, stack_model.predict(X_test))
print(f"4. STACKING Model Accuracy:      {acc_stack}")

acc_rf = accuracy_score(Y_test, rf_model.predict(X_test))
print(f"5. Random Forest Accuracy:       {acc_rf}")

import pickle

with open("stack_model.pkl", "wb") as f:
    pickle.dump(stack_model, f)

print("\nStacking model saved as stack_model.pkl")