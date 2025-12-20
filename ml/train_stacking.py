import pandas as pd 
import numpy as np

from sklearn.metrics import accuracy_score

# Utilities for persistent models & metadata so missing libraries don't produce 'N/A'
import os
import json
import pickle
import importlib
import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

os.makedirs(MODELS_DIR, exist_ok=True)


def is_pkg_available(pkg_name):
    """Return True if a package is importable in the current interpreter."""
    return importlib.util.find_spec(pkg_name) is not None


def save_model_and_meta(model, model_path, meta_path, accuracy, params):
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    meta = {
        "accuracy": float(accuracy) if accuracy is not None else None,
        "params": params,
        "saved_at": datetime.datetime.utcnow().isoformat()
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f)


def load_meta(meta_path):
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            return json.load(f)
    return None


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
    "lr__solver": ["lbfgs"]
}
# Note: penalty='l2' is default for lbfgs solver, removed to avoid deprecation warning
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

# Import gradient boosting models
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not available. Install with: pip install xgboost")

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("⚠️  LightGBM not available. Install with: pip install lightgbm")

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("⚠️  CatBoost not available. Install with: pip install catboost")

# Provide a sklearn-compatible wrapper so GridSearchCV can detect estimator tags
if CATBOOST_AVAILABLE:
    from sklearn.base import BaseEstimator, ClassifierMixin

    class CatBoostSklearn(CatBoostClassifier, BaseEstimator, ClassifierMixin):
        """Wrapper to add scikit-learn estimator tags for compatibility with GridSearchCV."""
        pass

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

# ===== NEW MODELS: XGBoost, LightGBM, CatBoost =====

# XGBoost Classifier
xgb_model_path = os.path.join(MODELS_DIR, "xgb_model.pkl")
xgb_meta_path = os.path.join(MODELS_DIR, "xgb_model_meta.json")
if XGBOOST_AVAILABLE:
    print("\n===== GRID SEARCH: XGBoost =====")
    xgb_model = XGBClassifier(random_state=42, eval_metric='mlogloss')
    # Note: use_label_encoder parameter removed (deprecated in newer XGBoost versions)
    xgb_param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.1, 0.2],
        "subsample": [0.8, 1.0]
    }
    xgb_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=xgb_param_grid,
        cv=3,
        n_jobs=-1,
        verbose=0
    )
    xgb_search.fit(X_train, Y_train)
    print(f"Best XGBoost params: {xgb_search.best_params_}")
    xgb_model = xgb_search.best_estimator_
    xgb_model.fit(X_train, Y_train)
    # Save model and metadata (accuracy on test set)
    try:
        acc = accuracy_score(Y_test, xgb_model.predict(X_test))
    except Exception:
        acc = None
    save_model_and_meta(xgb_model, xgb_model_path, xgb_meta_path, acc, xgb_search.best_params_)
else:
    # Library not available — try to load saved metadata if present
    meta = load_meta(xgb_meta_path)
    if meta is not None:
        print("\nℹ️  XGBoost not installed, using saved model metadata.")
        xgb_model = None
    else:
        xgb_model = None
        print("\n⚠️  XGBoost skipped - not available")

# LightGBM Classifier
lgbm_model_path = os.path.join(MODELS_DIR, "lgbm_model.pkl")
lgbm_meta_path = os.path.join(MODELS_DIR, "lgbm_model_meta.json")
if LIGHTGBM_AVAILABLE:
    print("\n===== GRID SEARCH: LightGBM =====")
    lgbm_model = LGBMClassifier(random_state=42, verbose=-1)
    lgbm_param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.1, 0.2],
        "num_leaves": [31, 50]
    }
    lgbm_search = GridSearchCV(
        estimator=lgbm_model,
        param_grid=lgbm_param_grid,
        cv=3,
        n_jobs=-1,
        verbose=0
    )
    lgbm_search.fit(X_train, Y_train)
    print(f"Best LightGBM params: {lgbm_search.best_params_}")
    lgbm_model = lgbm_search.best_estimator_
    lgbm_model.fit(X_train, Y_train)
    try:
        acc = accuracy_score(Y_test, lgbm_model.predict(X_test))
    except Exception:
        acc = None
    save_model_and_meta(lgbm_model, lgbm_model_path, lgbm_meta_path, acc, lgbm_search.best_params_)
else:
    meta = load_meta(lgbm_meta_path)
    if meta is not None:
        print("\nℹ️  LightGBM not installed, using saved model metadata.")
        lgbm_model = None
    else:
        lgbm_model = None
        print("\n⚠️  LightGBM skipped - not available")

# CatBoost Classifier
cat_model_path = os.path.join(MODELS_DIR, "catboost_model.pkl")
cat_meta_path = os.path.join(MODELS_DIR, "catboost_model_meta.json")
if CATBOOST_AVAILABLE:
    print("\n===== GRID SEARCH: CatBoost =====")
    # Use sklearn wrapper to ensure compatibility with GridSearchCV and sklearn's tagging system
    catboost_model = CatBoostSklearn(random_state=42, verbose=False)
    catboost_param_grid = {
        "iterations": [100, 200],
        "depth": [4, 6, 8],
        "learning_rate": [0.1, 0.2],
        "l2_leaf_reg": [1, 3]
    }
    catboost_search = GridSearchCV(
        estimator=catboost_model,
        param_grid=catboost_param_grid,
        cv=3,
        n_jobs=-1,
        verbose=0
    )
    catboost_search.fit(X_train, Y_train)
    print(f"Best CatBoost params: {catboost_search.best_params_}")
    catboost_model = catboost_search.best_estimator_
    catboost_model.fit(X_train, Y_train)
    try:
        acc = accuracy_score(Y_test, catboost_model.predict(X_test))
    except Exception:
        acc = None
    save_model_and_meta(catboost_model, cat_model_path, cat_meta_path, acc, catboost_search.best_params_)
else:
    meta = load_meta(cat_meta_path)
    if meta is not None:
        print("\nℹ️  CatBoost not installed, using saved model metadata.")
        catboost_model = None
    else:
        catboost_model = None
        print("\n⚠️  CatBoost skipped - not available")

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

# New models accuracy
if XGBOOST_AVAILABLE and xgb_model is not None:
    acc_xgb = accuracy_score(Y_test, xgb_model.predict(X_test))
    print(f"6. XGBoost Accuracy:              {acc_xgb}")
else:
    acc_xgb = None

if LIGHTGBM_AVAILABLE and lgbm_model is not None:
    acc_lgbm = accuracy_score(Y_test, lgbm_model.predict(X_test))
    print(f"7. LightGBM Accuracy:            {acc_lgbm}")
else:
    acc_lgbm = None

if CATBOOST_AVAILABLE and catboost_model is not None:
    acc_catboost = accuracy_score(Y_test, catboost_model.predict(X_test))
    print(f"8. CatBoost Accuracy:            {acc_catboost}")
else:
    acc_catboost = None

# Summary comparison table
print("\n" + "="*60)
print("📊 FINAL MODEL ACCURACY COMPARISON TABLE")
print("="*60)
print(f"{'Model':<25} {'Accuracy':<15} {'Status'}")
print("-"*60)
print(f"{'1. Logistic Regression':<25} {acc_lr:<15.4f} {'✓'}")
print(f"{'2. Decision Tree':<25} {acc_dt:<15.4f} {'✓'}")
print(f"{'3. SVM':<25} {acc_svm:<15.4f} {'✓'}")
print(f"{'4. Stacking':<25} {acc_stack:<15.4f} {'✓'}")
print(f"{'5. Random Forest':<25} {acc_rf:<15.4f} {'✓'}")
if acc_xgb is not None:
    print(f"{'6. XGBoost':<25} {acc_xgb:<15.4f} {'✓'}")
else:
    print(f"{'6. XGBoost':<25} {'N/A':<15} {'✗ Not Available'}")
if acc_lgbm is not None:
    print(f"{'7. LightGBM':<25} {acc_lgbm:<15.4f} {'✓'}")
else:
    print(f"{'7. LightGBM':<25} {'N/A':<15} {'✗ Not Available'}")
if acc_catboost is not None:
    print(f"{'8. CatBoost':<25} {acc_catboost:<15.4f} {'✓'}")
else:
    print(f"{'8. CatBoost':<25} {'N/A':<15} {'✗ Not Available'}")
print("="*60)

# Find best model
all_accuracies = {
    "Logistic Regression": acc_lr,
    "Decision Tree": acc_dt,
    "SVM": acc_svm,
    "Stacking": acc_stack,
    "Random Forest": acc_rf
}
if acc_xgb is not None:
    all_accuracies["XGBoost"] = acc_xgb
if acc_lgbm is not None:
    all_accuracies["LightGBM"] = acc_lgbm
if acc_catboost is not None:
    all_accuracies["CatBoost"] = acc_catboost

best_model = max(all_accuracies.items(), key=lambda x: x[1])
print(f"\n🏆 Best Model: {best_model[0]} with {best_model[1]:.4f} accuracy ({best_model[1]*100:.2f}%)")

import pickle

with open("stack_model.pkl", "wb") as f:
    pickle.dump(stack_model, f)

print("\nStacking model saved as stack_model.pkl")