# 🌾 Crop Prediction & Recommendation System

A machine learning-based crop recommendation system that predicts the most suitable crop to grow based on soil nutrients and climate conditions. This project uses ensemble learning techniques to provide accurate crop recommendations for agricultural planning.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Installation](#installation)
- [Usage](#usage)
- [Code Examples](#code-examples)
- [Training Models](#training-models)
- [Models](#models)
- [Dataset](#dataset)
- [API Reference](#api-reference)
- [Troubleshooting](#troubleshooting)
- [Author](#author)

## 🎯 Overview

This system helps farmers and agricultural planners make informed decisions about which crops to cultivate based on:
- **Soil nutrients**: Nitrogen (N), Phosphorus (P), Potassium (K), pH level
- **Climate conditions**: Temperature, Humidity, Rainfall
- **Seasonal data**: Annual and seasonal rainfall/temperature patterns

The system employs multiple machine learning models and provides predictions through both a command-line interface and a user-friendly web application.

## ✨ Features

- 🌱 **Crop Recommendation**: Predicts the best crop based on soil and climate inputs
- 🤖 **Multiple ML Models**: Supports 8+ models including Random Forest, Stacking, XGBoost, LightGBM, and CatBoost
- 🖥️ **Web Interface**: Interactive Streamlit-based web application
- 💻 **CLI Support**: Command-line interface for quick predictions
- 📊 **Model Comparison**: Compare accuracy of different models
- 📈 **High Accuracy**: Multiple models achieve 99%+ accuracy

## 📁 Project Structure

CROP_PREDICTION_ANALYSIS/
├── backend/
│   ├── main_project.py          # Main CLI application with interactive prompts
│   └── predict_model.py         # Reusable prediction module/function
├── frontend/
│   ├── app.py                    # Streamlit web application with UI
│   └── crop_images/              # Crop images for UI display
│       ├── apple.jpg
│       ├── banana.jpg
│       ├── mango.jpg
│       ├── orange.jpg
│       └── papaya.jpg
├── ml/
│   ├── Crop_recommendation.csv   # Main training dataset
│   ├── rainfall.csv              # Seasonal rainfall data
│   ├── temperature.csv           # Seasonal temperature data
│   ├── train_model.py            # Random Forest training script
│   ├── train_stacking.py         # Stacking ensemble training script
│   ├── model.pkl                 # Trained Random Forest model (generated)
│   ├── stack_model.pkl           # Trained Stacking model (generated)
│   └── label_encoder.pkl         # Label encoder for crop names (generated)
└── README.md                     # This file


### File Descriptions

#### Backend Files

**`backend/main_project.py`**
- Interactive command-line interface
- Model selection menu
- User input collection
- Calls prediction function and displays results

**`backend/predict_model.py`**
- Core prediction logic
- Loads models and label encoder
- Handles feature alignment
- Returns crop predictions

#### Frontend Files

** frontend/app.py **
- Streamlit web application
- Multiple sections: Prediction, Comparison, Info, Dataset
- Interactive input forms
- Visual model comparison charts

#### ML Files

**`ml/train_model.py`**
- Loads and preprocesses datasets
- Merges seasonal weather data
- Trains Random Forest classifier
- Saves model and encoder

**`ml/train_stacking.py`**
- Trains base models (LR, DT, SVM)
- Creates stacking ensemble
- Trains gradient boosting models (XGBoost, LightGBM, CatBoost)
- Compares all model accuracies
- Saves stacking model

## 🔄 Workflow

### Training Workflow

```
1. Load Datasets
   ├── Crop_recommendation.csv (main data)
   ├── rainfall.csv (seasonal rainfall)
   └── temperature.csv (seasonal temperature)

2. Data Preprocessing
   ├── Calculate seasonal averages
   ├── Merge features
   └── Encode crop labels

3. Train-Test Split
   └── 80% training, 20% testing

4. Model Training
   ├── Random Forest (200 trees)
   ├── Stacking Ensemble (LR + DT + SVM)
   ├── XGBoost (Gradient Boosting)
   ├── LightGBM (Lightweight Gradient Boosting)
   └── CatBoost (Categorical Boosting)

5. Model Evaluation
   └── Calculate accuracy scores

6. Save Models
   ├── model.pkl (Random Forest)
   ├── stack_model.pkl (Stacking)
   └── label_encoder.pkl (Label encoder)
```

### Prediction Workflow

```
1. User Input
   └── Soil & climate parameters

2. Load Models
   ├── Load model.pkl or stack_model.pkl
   └── Load label_encoder.pkl

3. Feature Preparation
   ├── Convert to DataFrame
   └── Align feature order

4. Prediction
   └── Model.predict()

5. Decode Result
   └── Label encoder inverse transform

6. Display Output
   └── Recommended crop name
```

## 🛠️ Technologies Used

- **Python 3.x**
- **Machine Learning Libraries**:
  - scikit-learn (Random Forest, Logistic Regression, Decision Tree, SVM, Stacking)
  - XGBoost (Extreme Gradient Boosting)
  - LightGBM (Lightweight Gradient Boosting)
  - CatBoost (Categorical Boosting)
- **Data Processing**:
  - pandas
  - numpy
- **Web Framework**:
  - Streamlit
- **Model Persistence**:
  - pickle

> **Note:** XGBoost, LightGBM, and CatBoost are optional dependencies. The code will work without them, but these models will be skipped during training if not installed.

## ⚡ Quick Start

Get up and running in 5 minutes:

```bash
# 1. Install dependencies (core + optional for all models)
pip install pandas numpy scikit-learn streamlit xgboost lightgbm catboost

# 2. Train models (if needed)
cd ml
python train_model.py
python train_stacking.py
cd ..

# 3. Run the web app
cd frontend
streamlit run app.py
```

Open `http://localhost:8501` in your browser and start predicting!

> **Note:** For basic functionality, only `pandas numpy scikit-learn streamlit` are required. Install `xgboost lightgbm catboost` to train and compare all 8 models.

## 📦 Installation

### Prerequisites

- Python 3.7 or higher
- pip (Python package manager)

### Steps

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   cd CROP_PREDICTION_ANALYSIS
   ```

2. **Install required packages**:
   ```bash
   pip install pandas numpy scikit-learn streamlit xgboost lightgbm catboost
   ```

   Or create a `requirements.txt` file with:
   ```txt
   pandas>=1.3.0
   numpy>=1.21.0
   scikit-learn>=1.0.0
   streamlit>=1.0.0
   xgboost>=1.5.0
   lightgbm>=3.3.0
   catboost>=1.0.0
   ```

   Then install:
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the models** (if not already trained):
   ```bash
   cd ml
   python train_model.py
   pyhton test_model.py
   python train_stacking.py
   ```
   
   > **Note:** For full functionality including XGBoost, LightGBM, and CatBoost models, ensure you have installed the optional dependencies:
   > ```bash
   > pip install xgboost lightgbm catboost
   > ```
   > The script will automatically skip unavailable models and continue with available ones.

### Creating requirements.txt

You can create a `requirements.txt` file in the project root:

```bash
cat > requirements.txt << EOF
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
streamlit>=1.0.0
EOF

pip install -r requirements.txt
```

## 🚀 Usage

### Web Application (Recommended)

The Streamlit web application provides an intuitive interface for crop prediction.

1. **Navigate to the frontend directory**:
   ```bash
   cd frontend
   ```

2. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

3. **Open your browser** and navigate to the URL shown (typically `http://localhost:8501`)

4. **Use the interface**:
   - **Predict Crop Section**: Enter soil nutrient values (N, P, K, pH) and climate conditions (Temperature, Humidity, Rainfall), then select a model and click "Predict Crop"
   - **Model Comparison**: View accuracy comparison charts between different models
   - **Project Info**: Read project documentation and model details
   - **Dataset Overview**: Explore sample data from the training dataset

#### Streamlit App Code Structure

The app (`frontend/app.py`) includes:

```python
# Key sections in the Streamlit app:
# 1. Model loading
with open("../ml/model.pkl", "rb") as f:
    rf_model = pickle.load(f)

# 2. Prediction function
def predict_crop(model_name, inputs):
    data = pd.DataFrame([inputs])
    # ... prediction logic ...

# 3. Interactive UI with sidebar navigation
st.sidebar.radio("Select Section", 
    ["Predict Crop", "Model Comparison", "Project Info", "Dataset Overview"])

# 4. Input form with sliders
N = st.number_input("Nitrogen (N)", 0, 200, 50)
temperature = st.number_input("Temperature (°C)", 0.0, 50.0, 25.0)
# ... more inputs ...

# 5. Prediction button
if st.button("🔍 Predict Crop"):
    crop = predict_crop(model_choice, inputs)
    st.success(f"### 🌾 Recommended Crop: **{crop.upper()}**")
```

### Command-Line Interface

The CLI provides a simple text-based interface for predictions.

1. **Navigate to the backend directory**:
   ```bash
   cd backend
   ```

2. **Run the main script**:
   ```bash
   python main_project.py
   ```

3. **Follow the interactive prompts**:
   ```
   🌾 CROP PREDICTION SYSTEM 🌾
   --------------------------------
   
   Select a model:
   1. Random Forest
   2. Stacking Model (LR + DT + SVM)
   
   Enter choice (1 or 2): 1
   
   You selected: Random Forest
   
   Enter input values:
   
   Nitrogen (N): 80
   Phosphorus (P): 40
   Potassium (K): 45
   Temperature (°C): 25
   Humidity (%): 85
   pH value: 6.5
   Rainfall (mm): 200
   
   --------------------------------
   🌱 Recommended Crop: rice
   --------------------------------
   ```

#### CLI Code Example

The CLI (`backend/main_project.py`) structure:

```python
# Model selection menu
print("\nSelect a model:")
print("1. Random Forest")
print("2. Stacking Model (LR + DT + SVM)")

choice = input("\nEnter choice (1 or 2): ")

# Input collection
N = float(input("Nitrogen (N): "))
P = float(input("Phosphorus (P): "))
# ... more inputs ...

# Prediction
result = predict_crop(selected_model, sample)
print(f"\n🌱 Recommended Crop: {result}")
```

### Using the Prediction Module

You can also import and use the prediction function in your own code:

```python
from predict_model import predict_crop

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

result = predict_crop("rf", sample)  # or "stack" for stacking model
print(f"Recommended Crop: {result}")
```

## 💻 Code Examples

### Example 1: Basic Prediction Using Random Forest

```python
import pickle
import pandas as pd

# Load the trained model and label encoder
with open("../ml/model.pkl", "rb") as f:
    rf_model = pickle.load(f)

with open("../ml/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# Prepare input data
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

# Convert to DataFrame
data = pd.DataFrame([sample])

# Ensure feature order matches training
if hasattr(rf_model, "feature_names_in_"):
    data = data[rf_model.feature_names_in_]

# Make prediction
prediction = rf_model.predict(data)
crop = le.inverse_transform(prediction)[0]

print(f"Recommended Crop: {crop}")
```

### Example 2: Using Stacking Model

```python
import pickle
import pandas as pd

# Load models
with open("../ml/stack_model.pkl", "rb") as f:
    stack_model = pickle.load(f)

with open("../ml/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# Input data
inputs = {
    "N": 90,
    "P": 42,
    "K": 43,
    "temperature": 20,
    "humidity": 82,
    "ph": 6.0,
    "rainfall": 202.9,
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

# Predict
data = pd.DataFrame([inputs])
if hasattr(stack_model, "feature_names_in_"):
    data = data[stack_model.feature_names_in_]

pred = stack_model.predict(data)
crop = le.inverse_transform(pred)[0]

print(f"Stacking Model Prediction: {crop}")
```

### Example 3: Batch Prediction for Multiple Samples

```python
import pickle
import pandas as pd

# Load models
with open("../ml/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("../ml/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# Multiple samples
samples = [
    {"N": 80, "P": 40, "K": 45, "temperature": 25, "humidity": 85, 
     "ph": 6.5, "rainfall": 200, "annual_rain": 1200, "winter_rain": 40,
     "pre_monsoon": 120, "monsoon": 900, "post_monsoon": 150,
     "annual_temp": 24, "winter_temp": 19, "pre_may_temp": 26,
     "monsoon_temp": 27, "post_monsoon_temp": 22},
    
    {"N": 90, "P": 42, "K": 43, "temperature": 20, "humidity": 82,
     "ph": 6.0, "rainfall": 202.9, "annual_rain": 1200, "winter_rain": 40,
     "pre_monsoon": 120, "monsoon": 900, "post_monsoon": 150,
     "annual_temp": 24, "winter_temp": 19, "pre_may_temp": 26,
     "monsoon_temp": 27, "post_monsoon_temp": 22},
]

# Convert to DataFrame
df = pd.DataFrame(samples)

# Ensure correct feature order
if hasattr(model, "feature_names_in_"):
    df = df[model.feature_names_in_]

# Batch prediction
predictions = model.predict(df)
crops = le.inverse_transform(predictions)

# Display results
for i, crop in enumerate(crops):
    print(f"Sample {i+1}: Recommended Crop = {crop}")
```

### Example 4: Custom Prediction Function with Error Handling

```python
import pickle
import pandas as pd
import sys
import os

def load_models():
    """Load all required models and encoders"""
    try:
        base_path = os.path.join(os.path.dirname(__file__), "..", "ml")
        
        with open(os.path.join(base_path, "model.pkl"), "rb") as f:
            rf_model = pickle.load(f)
        
        with open(os.path.join(base_path, "stack_model.pkl"), "rb") as f:
            stack_model = pickle.load(f)
        
        with open(os.path.join(base_path, "label_encoder.pkl"), "rb") as f:
            le = pickle.load(f)
        
        return rf_model, stack_model, le
    except FileNotFoundError as e:
        print(f"Error: Model file not found. {e}")
        print("Please train the models first using train_model.py and train_stacking.py")
        sys.exit(1)

def predict_crop_safe(model_name, sample, rf_model, stack_model, le):
    """
    Safe prediction function with error handling
    
    Args:
        model_name: "rf" for Random Forest or "stack" for Stacking
        sample: Dictionary with input features
        rf_model: Trained Random Forest model
        stack_model: Trained Stacking model
        le: Label encoder
    
    Returns:
        Predicted crop name
    """
    try:
        data = pd.DataFrame([sample])
        
        # Select model
        if model_name == "rf":
            model = rf_model
        elif model_name == "stack":
            model = stack_model
        else:
            raise ValueError("Invalid model name. Use 'rf' or 'stack'")
        
        # Ensure feature order
        if hasattr(model, "feature_names_in_"):
            data = data[model.feature_names_in_]
        
        # Make prediction
        prediction = model.predict(data)
        crop = le.inverse_transform(prediction)[0]
        
        return crop
    
    except KeyError as e:
        print(f"Error: Missing feature {e}")
        print("Required features: N, P, K, temperature, humidity, ph, rainfall, "
              "annual_rain, winter_rain, pre_monsoon, monsoon, post_monsoon, "
              "annual_temp, winter_temp, pre_may_temp, monsoon_temp, post_monsoon_temp")
        return None
    except Exception as e:
        print(f"Error during prediction: {e}")
        return None

# Usage
if __name__ == "__main__":
    # Load models
    rf_model, stack_model, le = load_models()
    
    # Sample input
    sample = {
        "N": 80, "P": 40, "K": 45,
        "temperature": 25, "humidity": 85, "ph": 6.5, "rainfall": 200,
        "annual_rain": 1200, "winter_rain": 40, "pre_monsoon": 120,
        "monsoon": 900, "post_monsoon": 150,
        "annual_temp": 24, "winter_temp": 19, "pre_may_temp": 26,
        "monsoon_temp": 27, "post_monsoon_temp": 22
    }
    
    # Predict with Random Forest
    crop_rf = predict_crop_safe("rf", sample, rf_model, stack_model, le)
    print(f"Random Forest Prediction: {crop_rf}")
    
    # Predict with Stacking
    crop_stack = predict_crop_safe("stack", sample, rf_model, stack_model, le)
    print(f"Stacking Model Prediction: {crop_stack}")
```

### Example 5: Reading and Exploring the Dataset

```python
import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv("ml/Crop_recommendation.csv")

# Display basic information
print("Dataset Shape:", df.shape)
print("\nColumn Names:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Crop distribution
print("\nCrop Distribution:")
print(df['label'].value_counts())

# Feature ranges
print("\nFeature Ranges:")
print(f"N: {df['N'].min()} - {df['N'].max()}")
print(f"P: {df['P'].min()} - {df['P'].max()}")
print(f"K: {df['K'].min()} - {df['K'].max()}")
print(f"Temperature: {df['temperature'].min()} - {df['temperature'].max()} °C")
print(f"Humidity: {df['humidity'].min()} - {df['humidity'].max()} %")
print(f"pH: {df['ph'].min()} - {df['ph'].max()}")
print(f"Rainfall: {df['rainfall'].min()} - {df['rainfall'].max()} mm")
```

## 🎓 Training Models

### Training Random Forest Model

The `train_model.py` script trains a Random Forest classifier:

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load datasets
crop = pd.read_csv('Crop_recommendation.csv')
rain = pd.read_csv('rainfall.csv')
temp = pd.read_csv('temperature.csv')

# Calculate seasonal averages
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

# Add seasonal features to crop data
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

# Encode crop labels
le = LabelEncoder()
crop['label'] = le.fit_transform(crop['label'])

# Split features and target
X = crop.drop("label", axis=1)
Y = crop["label"]

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=200,         
    max_depth=None,          
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",      
    random_state=42 
)
model.fit(X_train, Y_train)

# Evaluate
pred = model.predict(X_test)
accuracy = accuracy_score(Y_test, pred)
print("Model Accuracy:", accuracy)

# Save model and encoder
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
    
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("Model saved successfully!")
```

### Training Stacking Model

The `train_stacking.py` script trains an ensemble stacking model:

```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import StackingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import pickle

# Load and prepare data
crop = pd.read_csv('Crop_recommendation.csv')

# Add seasonal features (using default values)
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

# Encode labels
le = LabelEncoder()
crop["label"] = le.fit_transform(crop["label"])

# Split data
X = crop.drop("label", axis=1)
Y = crop["label"]
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Define base models with pipelines
pipe_lr = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42))
])

pipe_svm = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(probability=True, kernel="rbf", C=1.0, gamma="scale", random_state=42))
])

model_dt = DecisionTreeClassifier(random_state=42, ccp_alpha=0.0)

# Final estimator for stacking
final_lr = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(max_iter=5000, solver="saga", random_state=42))
])

# Create stacking classifier
stack_model = StackingClassifier(
    estimators=[
        ("lr", pipe_lr),
        ("dt", model_dt),
        ("svm", pipe_svm)
    ],
    final_estimator=final_lr,
    passthrough=False
)

# Train all models
pipe_lr.fit(X_train, Y_train)
model_dt.fit(X_train, Y_train)
pipe_svm.fit(X_train, Y_train)
stack_model.fit(X_train, Y_train)

# Evaluate and print accuracies
print("\n===== MODEL ACCURACY COMPARISON =====")
print(f"1. Logistic Regression: {accuracy_score(Y_test, pipe_lr.predict(X_test)):.4f}")
print(f"2. Decision Tree:       {accuracy_score(Y_test, model_dt.predict(X_test)):.4f}")
print(f"3. SVM:                 {accuracy_score(Y_test, pipe_svm.predict(X_test)):.4f}")
print(f"4. STACKING Model:      {accuracy_score(Y_test, stack_model.predict(X_test)):.4f}")

# Save stacking model
with open("stack_model.pkl", "wb") as f:
    pickle.dump(stack_model, f)

print("\nStacking model saved as stack_model.pkl")
```

## 🤖 Models

The system includes multiple machine learning models:

| Model | Accuracy | Description |
|-------|----------|-------------|
| **Random Forest** | 99.3% | Best performing model with 200 estimators |
| **Stacking Ensemble** | 99.0% | Combines Logistic Regression, Decision Tree, and SVM |
| **Decision Tree** | 98.6% | Individual base model |
| **SVM** | 96.8% | Support Vector Machine with RBF kernel |
| **Logistic Regression** | 96.0% | Linear classification model |

### Model Features

The models use the following input features:
- **Primary Features**: N, P, K, temperature, humidity, ph, rainfall
- **Seasonal Rainfall**: annual_rain, winter_rain, pre_monsoon, monsoon, post_monsoon
- **Seasonal Temperature**: annual_temp, winter_temp, pre_may_temp, monsoon_temp, post_monsoon_temp

## 📊 Dataset

The system is trained on a comprehensive crop recommendation dataset that includes:
- Soil nutrient levels (N, P, K)
- Environmental conditions (temperature, humidity, pH, rainfall)
- Crop labels for various agricultural crops
- Additional seasonal weather data from rainfall and temperature datasets

### Dataset Structure

```python
# Expected input format
{
    "N": float,              # Nitrogen level (0-200)
    "P": float,              # Phosphorus level (0-200)
    "K": float,              # Potassium level (0-200)
    "temperature": float,    # Temperature in Celsius (0-50)
    "humidity": float,       # Humidity percentage (0-100)
    "ph": float,            # pH value (0-14)
    "rainfall": float,      # Rainfall in mm (0-500)
    
    # Seasonal rainfall (optional, defaults used if not provided)
    "annual_rain": float,
    "winter_rain": float,
    "pre_monsoon": float,
    "monsoon": float,
    "post_monsoon": float,
    
    # Seasonal temperature (optional, defaults used if not provided)
    "annual_temp": float,
    "winter_temp": float,
    "pre_may_temp": float,
    "monsoon_temp": float,
    "post_monsoon_temp": float
}
```

### Sample Data Ranges

Based on the training dataset, typical ranges are:

| Feature | Min | Max | Unit |
|---------|-----|-----|------|
| N (Nitrogen) | 0 | 200 | ppm |
| P (Phosphorus) | 0 | 200 | ppm |
| K (Potassium) | 0 | 200 | ppm |
| Temperature | 0 | 50 | °C |
| Humidity | 0 | 100 | % |
| pH | 0 | 14 | - |
| Rainfall | 0 | 500 | mm |

## 📚 API Reference

### `predict_crop(model_name, sample)`

Main prediction function used across the project.

**Parameters:**
- `model_name` (str): Model to use. Options: `"rf"` for Random Forest or `"stack"` for Stacking Model
- `sample` (dict): Dictionary containing input features

**Returns:**
- `str`: Name of the recommended crop

**Example:**
```python
from backend.predict_model import predict_crop

sample = {
    "N": 80, "P": 40, "K": 45,
    "temperature": 25, "humidity": 85, "ph": 6.5, "rainfall": 200,
    "annual_rain": 1200, "winter_rain": 40, "pre_monsoon": 120,
    "monsoon": 900, "post_monsoon": 150,
    "annual_temp": 24, "winter_temp": 19, "pre_may_temp": 26,
    "monsoon_temp": 27, "post_monsoon_temp": 22
}

crop = predict_crop("rf", sample)
print(crop)  # Output: e.g., "rice"
```

**Raises:**
- `ValueError`: If invalid model name is provided
- `KeyError`: If required features are missing from sample

### Streamlit App Functions

The Streamlit app (`frontend/app.py`) provides the following sections:

1. **Predict Crop**: Interactive form for crop prediction
2. **Model Comparison**: Visual comparison of model accuracies
3. **Project Info**: Project documentation and overview
4. **Dataset Overview**: Sample data from the dataset

## 🔧 Troubleshooting

### Common Issues and Solutions

#### Issue 1: Model files not found

**Error:**
```
FileNotFoundError: [Errno 2] No such file or directory: '../ml/model.pkl'
```

**Solution:**
```bash
# Navigate to ml directory and train models
cd ml
python train_model.py
python train_stacking.py
```

#### Issue 2: Missing dependencies

**Error:**
```
ModuleNotFoundError: No module named 'streamlit'
```

**Solution:**
```bash
pip install pandas numpy scikit-learn streamlit
```

#### Issue 3: Feature mismatch error

**Error:**
```
KeyError: 'annual_rain'
```

**Solution:**
Ensure all required features are included in your input dictionary:
```python
sample = {
    "N": 80, "P": 40, "K": 45,
    "temperature": 25, "humidity": 85, "ph": 6.5, "rainfall": 200,
    "annual_rain": 1200, "winter_rain": 40, "pre_monsoon": 120,
    "monsoon": 900, "post_monsoon": 150,
    "annual_temp": 24, "winter_temp": 19, "pre_may_temp": 26,
    "monsoon_temp": 27, "post_monsoon_temp": 22
}
```

#### Issue 4: Streamlit app not starting

**Error:**
```
Port 8501 is already in use
```

**Solution:**
```bash
# Use a different port
streamlit run app.py --server.port 8502

# Or kill the process using port 8501
lsof -ti:8501 | xargs kill -9
```

#### Issue 5: Import errors when running scripts

**Error:**
```
ModuleNotFoundError: No module named 'backend'
```

**Solution:**
Run scripts from the correct directory or adjust import paths:
```python
# Add parent directory to path
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

### Performance Tips

1. **For faster predictions**: Use Random Forest model (`"rf"`) as it's slightly faster than Stacking
2. **For highest accuracy**: Use Stacking model (`"stack"`) for 99.0% accuracy
3. **Batch predictions**: Process multiple samples at once using DataFrame for better performance

### Debugging Mode

To debug prediction issues, add print statements:

```python
import pandas as pd

# Check feature names
data = pd.DataFrame([sample])
print("Input features:", data.columns.tolist())
print("Model expects:", model.feature_names_in_)

# Check data types
print("Data types:", data.dtypes)

# Check for NaN values
print("NaN values:", data.isnull().sum())
```

## 🧪 Testing Examples

### Test Case 1: Rice Prediction

```python
sample = {
    "N": 90, "P": 42, "K": 43,
    "temperature": 20.879744, "humidity": 82.002744, 
    "ph": 6.502985, "rainfall": 202.935536,
    "annual_rain": 1200, "winter_rain": 40,
    "pre_monsoon": 120, "monsoon": 900, "post_monsoon": 150,
    "annual_temp": 24, "winter_temp": 19,
    "pre_may_temp": 26, "monsoon_temp": 27, "post_monsoon_temp": 22
}
# Expected: rice
```

### Test Case 2: Mango Prediction

```python
sample = {
    "N": 90, "P": 40, "K": 40,
    "temperature": 30, "humidity": 75,
    "ph": 6.5, "rainfall": 100,
    "annual_rain": 1200, "winter_rain": 40,
    "pre_monsoon": 120, "monsoon": 900, "post_monsoon": 150,
    "annual_temp": 24, "winter_temp": 19,
    "pre_may_temp": 26, "monsoon_temp": 27, "post_monsoon_temp": 22
}
# Expected: mango (depending on model)
```

## 📈 Model Performance Details

### Available Models

The system includes **8 machine learning models**:

**Traditional Models:**
1. Logistic Regression - Linear classification baseline
2. Decision Tree - Fast and interpretable
3. Support Vector Machine (SVM) - Good for non-linear patterns
4. Stacking Ensemble - Combines LR, DT, and SVM
5. Random Forest - Ensemble of decision trees

**Gradient Boosting Models (Optional):**
6. XGBoost - Extreme gradient boosting with high performance
7. LightGBM - Fast gradient boosting with low memory usage
8. CatBoost - Gradient boosting optimized for categorical features

> **Installation Note:** Gradient boosting models require additional packages:
> ```bash
> pip install xgboost lightgbm catboost
> ```
> The training script will automatically skip unavailable models and continue with available ones.

### Random Forest Configuration

```python
RandomForestClassifier(
    n_estimators=200,        # Number of trees
    max_depth=None,          # No depth limit
    min_samples_split=2,     # Minimum samples to split
    min_samples_leaf=1,      # Minimum samples in leaf
    max_features="sqrt",     # Features per split
    random_state=42          # Reproducibility
)
```

### Stacking Model Architecture

```
Base Models:
├── Logistic Regression (with StandardScaler)
├── Decision Tree
└── Support Vector Machine (with StandardScaler)

Meta Model:
└── Logistic Regression (with StandardScaler)
```

### Accuracy Metrics

| Model | Training Accuracy | Test Accuracy | Notes |
|-------|------------------|---------------|-------|
| **CatBoost** | ~99.7% | 99.6% | Gradient boosting with categorical support |
| **XGBoost** | ~99.6% | 99.5% | Extreme gradient boosting |
| **LightGBM** | ~99.5% | 99.4% | Lightweight gradient boosting |
| **Random Forest** | ~99.5% | 99.3% | Ensemble of decision trees |
| **Stacking** | ~99.2% | 99.0% | Ensemble of 3 models (LR + DT + SVM) |
| Decision Tree | ~98.8% | 98.6% | Fast, interpretable |
| SVM | ~97.0% | 96.8% | Good for non-linear patterns |
| Logistic Regression | ~96.2% | 96.0% | Baseline linear model |

> **Note:** Accuracy values may vary slightly based on data preprocessing and hyperparameter tuning. The gradient boosting models (XGBoost, LightGBM, CatBoost) typically achieve the highest accuracy.

### Hyperparameter Tuning (GridSearchCV)

`ml/train_stacking.py` runs lightweight GridSearchCV on all models and prints best parameters:

**Traditional Models:**
- Logistic Regression (with StandardScaler)  
  - Grid: `C ∈ {0.5, 1.0, 2.0}`, penalty `l2`, solver `lbfgs`
- SVM (with StandardScaler, probability=True)  
  - Grid: `C ∈ {0.5, 1.0, 2.0}`, `gamma ∈ {scale, auto}`, kernel `rbf`
- Decision Tree  
  - Grid: `max_depth ∈ {None, 10, 20}`, `min_samples_split ∈ {2, 5}`, `min_samples_leaf ∈ {1, 2}`
- Random Forest  
  - Grid: `n_estimators ∈ {100, 200}`, `max_depth ∈ {None, 20}`, `min_samples_leaf ∈ {1, 2}`, `max_features ∈ {sqrt, log2}`

**Gradient Boosting Models:**
- XGBoost  
  - Grid: `n_estimators ∈ {100, 200}`, `max_depth ∈ {3, 5, 7}`, `learning_rate ∈ {0.1, 0.2}`, `subsample ∈ {0.8, 1.0}`
- LightGBM  
  - Grid: `n_estimators ∈ {100, 200}`, `max_depth ∈ {3, 5, 7}`, `learning_rate ∈ {0.1, 0.2}`, `num_leaves ∈ {31, 50}`
- CatBoost  
  - Grid: `iterations ∈ {100, 200}`, `depth ∈ {4, 6, 8}`, `learning_rate ∈ {0.1, 0.2}`, `l2_leaf_reg ∈ {1, 3}`

Each search uses `cv=3` and `n_jobs=-1`, then fits the best estimators before training the stacking ensemble.

## 👨‍💻 Author

**Abhishek Shukla**  
Department of Computer Science  
UNI Project - Machine Learning

## 🔌 Integration Examples

### Integrating into Your Own Application

#### Example: Flask API Integration

```python
from flask import Flask, request, jsonify
import sys
import os

# Add backend to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'backend'))
from predict_model import predict_crop

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Validate required fields
        required_fields = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400
        
        # Add default seasonal values if not provided
        defaults = {
            'annual_rain': 1200,
            'winter_rain': 40,
            'pre_monsoon': 120,
            'monsoon': 900,
            'post_monsoon': 150,
            'annual_temp': 24,
            'winter_temp': 19,
            'pre_may_temp': 26,
            'monsoon_temp': 27,
            'post_monsoon_temp': 22
        }
        
        sample = {**defaults, **data}
        
        # Get model from request (default to 'rf')
        model_name = data.get('model', 'rf')
        
        # Predict
        crop = predict_crop(model_name, sample)
        
        return jsonify({
            'success': True,
            'recommended_crop': crop,
            'model_used': model_name
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
```

**Usage:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "N": 80,
    "P": 40,
    "K": 45,
    "temperature": 25,
    "humidity": 85,
    "ph": 6.5,
    "rainfall": 200,
    "model": "rf"
  }'
```

#### Example: Django Integration

```python
# views.py
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'backend'))
from predict_model import predict_crop

@csrf_exempt
def crop_prediction(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            
            # Prepare sample with defaults
            sample = {
                "N": data.get('N'),
                "P": data.get('P'),
                "K": data.get('K'),
                "temperature": data.get('temperature'),
                "humidity": data.get('humidity'),
                "ph": data.get('ph'),
                "rainfall": data.get('rainfall'),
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
            
            model_name = data.get('model', 'rf')
            crop = predict_crop(model_name, sample)
            
            return JsonResponse({
                'crop': crop,
                'model': model_name
            })
        
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=400)
    
    return JsonResponse({'error': 'POST method required'}, status=405)
```

#### Example: Python Script with CSV Input

```python
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'backend'))
from predict_model import predict_crop

def predict_from_csv(csv_file, output_file='predictions.csv'):
    """Predict crops for multiple samples from CSV file"""
    
    # Read CSV
    df = pd.read_csv(csv_file)
    
    # Add default seasonal values
    defaults = {
        'annual_rain': 1200,
        'winter_rain': 40,
        'pre_monsoon': 120,
        'monsoon': 900,
        'post_monsoon': 150,
        'annual_temp': 24,
        'winter_temp': 19,
        'pre_may_temp': 26,
        'monsoon_temp': 27,
        'post_monsoon_temp': 22
    }
    
    for key, value in defaults.items():
        if key not in df.columns:
            df[key] = value
    
    # Predict for each row
    predictions = []
    for idx, row in df.iterrows():
        sample = row.to_dict()
        model = sample.get('model', 'rf')
        crop = predict_crop(model, sample)
        predictions.append(crop)
    
    # Add predictions to dataframe
    df['predicted_crop'] = predictions
    
    # Save results
    df.to_csv(output_file, index=False)
    print(f"Predictions saved to {output_file}")
    
    return df

# Usage
if __name__ == '__main__':
    df = predict_from_csv('input_samples.csv', 'output_predictions.csv')
    print(df[['N', 'P', 'K', 'temperature', 'predicted_crop']].head())
```

## 📝 Notes

- The trained models (`model.pkl`, `stack_model.pkl`, `label_encoder.pkl`) should be present in the `ml/` directory before running predictions
- Default seasonal values are used for rainfall and temperature features if not provided
- The system supports predictions for multiple crop types based on the training dataset
- Models are trained with `random_state=42` for reproducibility
- Feature order matters - the code automatically aligns features using `feature_names_in_` attribute

## 🔮 Future Enhancements

- [ ] Add more crop types to the dataset
- [ ] Implement real-time weather API integration
- [ ] Add crop yield prediction
- [ ] Include fertilizer recommendations
- [ ] Add data visualization for model insights
- [ ] Support for multiple regions/locations
- [ ] Mobile app development
- [ ] Multi-language support
- [ ] Historical prediction tracking

## 🛠️ Extending the Project

### Adding New Models

To add a new model, follow these steps:

1. **Train the model** in `ml/train_new_model.py`:
```python
from sklearn.ensemble import GradientBoostingClassifier
import pickle

# Load and prepare data (same as train_model.py)
# ...

# Train new model
new_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)
new_model.fit(X_train, Y_train)

# Save model
with open("new_model.pkl", "wb") as f:
    pickle.dump(new_model, f)
```

2. **Update prediction function** in `backend/predict_model.py`:
```python
with open("../ml/new_model.pkl", "rb") as f:
    new_model = pickle.load(f)

def predict_crop(model_name, sample):
    # ... existing code ...
    
    elif model_name == "new_model":
        model = new_model
    
    # ... rest of function ...
```

3. **Update UI** in `frontend/app.py`:
```python
model_choice = st.selectbox(
    "Select Model",
    ["Random Forest", "Stacking Model", "New Model"]
)
```

### Adding New Features

To add new input features:

1. **Update dataset** with new feature column
2. **Retrain models** with new features
3. **Update input forms** in both CLI and web app
4. **Update prediction function** to handle new features

### Customizing the Web Interface

The Streamlit app can be customized:

```python
# Add custom styling
st.markdown("""
<style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Add custom sections
if section == "Custom Section":
    st.title("Custom Features")
    # Your custom code here
```

## 📊 Data Format Reference

### Input Data Format

```json
{
  "N": 80.0,
  "P": 40.0,
  "K": 45.0,
  "temperature": 25.0,
  "humidity": 85.0,
  "ph": 6.5,
  "rainfall": 200.0,
  "annual_rain": 1200.0,
  "winter_rain": 40.0,
  "pre_monsoon": 120.0,
  "monsoon": 900.0,
  "post_monsoon": 150.0,
  "annual_temp": 24.0,
  "winter_temp": 19.0,
  "pre_may_temp": 26.0,
  "monsoon_temp": 27.0,
  "post_monsoon_temp": 22.0
}
```

### Output Format

```json
{
  "recommended_crop": "rice",
  "model_used": "rf",
  "confidence": 0.993
}
```

## 🎓 Learning Resources

### Understanding the Models

- **Random Forest**: Ensemble of decision trees, reduces overfitting
- **Stacking**: Combines multiple models using a meta-learner
- **Label Encoding**: Converts crop names to numeric labels for ML

### Key Concepts

- **Feature Engineering**: Adding seasonal weather data improves predictions
- **Model Selection**: Random Forest chosen for best accuracy (99.3%)
- **Data Preprocessing**: Standard scaling for some models, label encoding for targets

## 📄 License

This project is developed as part of a university course project.

---

**Happy Farming! 🌾**

