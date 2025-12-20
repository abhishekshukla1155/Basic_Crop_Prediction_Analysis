# 📊 Engineered Features Display Guide

This guide shows how the engineered features appear in different parts of your project.

## 🌟 Where You'll See the Engineered Features

### 1. **During Training** (`train_model.py` and `train_stacking.py`)

When you run the training scripts, you'll see:

```
📊 Engineered Features Added to Dataset:
--------------------------------
  🌧️  rainfall_intensity: rainfall / 10
  🌡️  temperature_category: 1 (Cold <20°C), 2 (Moderate 20-30°C), 3 (Hot ≥30°C)
  💧 humidity_category: 1 (Dry <40%), 2 (Moderate 40-70%), 3 (Humid ≥70%)
  📋 Total Features: 20
--------------------------------
```

### 2. **Command-Line Interface** (`main_project.py`)

When you run the CLI, you'll see the engineered features displayed:

```
🌾 CROP PREDICTION SYSTEM 🌾
--------------------------------

Enter input values:

Nitrogen (N): 80
Phosphorus (P): 40
Potassium (K): 45
Temperature (°C): 25
Humidity (%): 85
pH value: 6.5
Rainfall (mm): 200

📊 Engineered Features Added:
--------------------------------
  🌧️  Rainfall Intensity: 20.00 (rainfall/10)
  🌡️  Temperature Category: 2 - Moderate (20-30°C)
  💧 Humidity Category: 3 - Humid (≥70%)
--------------------------------

--------------------------------
🌱 Recommended Crop: rice
--------------------------------
```

### 3. **Web Application** (`frontend/app.py`)

In the Streamlit web app, the engineered features appear as **metric cards** above the prediction result:

```
┌─────────────────────────────────────────┐
│  📊 Engineered Features                 │
├─────────────────────────────────────────┤
│  🌧️ Rainfall Intensity    │  🌡️ Temp Category  │  💧 Humidity Category │
│      20.00                │      2              │      3                 │
│      (rainfall/10)        │  (Moderate 20-30°C) │  (Humid ≥70%)          │
└─────────────────────────────────────────┘

🌾 Recommended Crop: RICE
```

### 4. **Python Script** (`predict_model.py`)

When using the prediction module directly:

```python
📊 Engineered Features Added:
--------------------------------
  🌧️  Rainfall Intensity: 20.00 (rainfall/10)
  🌡️  Temperature Category: 2 - Moderate (20-30°C)
  💧 Humidity Category: 3 - Humid (≥70%)
--------------------------------

Model Used: RF
Recommended Crop: rice
```

## 📋 Feature Categories Explained

### 🌧️ Rainfall Intensity
- **Formula**: `rainfall / 10`
- **Purpose**: Normalizes rainfall values for better model performance
- **Example**: 200mm rainfall → 20.0 intensity

### 🌡️ Temperature Category
- **Category 1**: Cold (< 20°C) - Suitable for cool-season crops
- **Category 2**: Moderate (20-30°C) - Ideal for most crops
- **Category 3**: Hot (≥ 30°C) - Suitable for heat-tolerant crops

### 💧 Humidity Category
- **Category 1**: Dry (< 40%) - Low humidity conditions
- **Category 2**: Moderate (40-70%) - Balanced humidity
- **Category 3**: Humid (≥ 70%) - High humidity conditions

## 🔍 How to Verify Features Are Working

### Method 1: Check Training Output
```bash
cd ml
python train_model.py
```
Look for the "📊 Engineered Features Added to Dataset" section.

### Method 2: Run CLI and Check Output
```bash
cd backend
python main_project.py
```
Enter values and check the "📊 Engineered Features Added" section.

### Method 3: Check Web App
```bash
cd frontend
streamlit run app.py
```
After clicking "Predict Crop", you'll see metric cards showing the engineered features.

### Method 4: Inspect DataFrame (Debug)
Add this to any prediction script:
```python
sample_with_features = add_engineered_features(sample)
data = pd.DataFrame([sample_with_features])
print("\nAll Features:")
print(data.columns.tolist())
print("\nFeature Values:")
print(data.iloc[0])
```

## 🎯 Feature Values Examples

| Input | Rainfall Intensity | Temp Category | Humidity Category |
|-------|-------------------|---------------|-------------------|
| rainfall=150, temp=18, humidity=35 | 15.0 | 1 (Cold) | 1 (Dry) |
| rainfall=200, temp=25, humidity=60 | 20.0 | 2 (Moderate) | 2 (Moderate) |
| rainfall=300, temp=32, humidity=85 | 30.0 | 3 (Hot) | 3 (Humid) |

## ⚠️ Important Notes

1. **Models Must Be Retrained**: After adding engineered features, you must retrain your models:
   ```bash
   cd ml
   python train_model.py
   python train_stacking.py
   ```

2. **Feature Order**: The models automatically handle feature alignment using `feature_names_in_` attribute.

3. **Automatic Addition**: You don't need to manually add these features - they're automatically calculated in the prediction pipeline.

4. **Total Features**: Your models now use **20 features** instead of 17:
   - Original: 7 (N, P, K, temperature, humidity, ph, rainfall)
   - Seasonal: 10 (annual_rain, winter_rain, pre_monsoon, monsoon, post_monsoon, annual_temp, winter_temp, pre_may_temp, monsoon_temp, post_monsoon_temp)
   - Engineered: 3 (rainfall_intensity, temperature_category, humidity_category)

## 🚀 Quick Test

Run this to see the features in action:

```python
from backend.predict_model import add_engineered_features

sample = {
    "N": 80, "P": 40, "K": 45,
    "temperature": 25, "humidity": 85, "ph": 6.5, "rainfall": 200,
    "annual_rain": 1200, "winter_rain": 40, "pre_monsoon": 120,
    "monsoon": 900, "post_monsoon": 150,
    "annual_temp": 24, "winter_temp": 19, "pre_may_temp": 26,
    "monsoon_temp": 27, "post_monsoon_temp": 22
}

features = add_engineered_features(sample)
print("Engineered Features:")
print(f"  rainfall_intensity: {features['rainfall_intensity']}")
print(f"  temperature_category: {features['temperature_category']}")
print(f"  humidity_category: {features['humidity_category']}")
```

---

**Happy Coding! 🌾**

