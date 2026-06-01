import pandas as pd
import pickle
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# LOAD DATASETS
# ==================================================

print("=" * 50)
print("Loading Datasets...")
print("=" * 50)

calories = pd.read_csv("calories.csv")
exercise = pd.read_csv("exercise.csv")

print("\nDatasets Loaded Successfully!")

print(f"Calories Dataset Shape: {calories.shape}")
print(f"Exercise Dataset Shape: {exercise.shape}")

# ==================================================
# MERGE DATASETS
# ==================================================

data = pd.concat(
    [exercise, calories["Calories"]],
    axis=1
)

print("\nDatasets Merged Successfully!")
print(f"Final Dataset Shape: {data.shape}")

# ==================================================
# DATA CLEANING
# ==================================================

print("\nChecking Missing Values...")

missing_values = data.isnull().sum()

print(missing_values)

if missing_values.sum() == 0:
    print("No Missing Values Found")
else:
    print("Missing Values Detected")

# ==================================================
# ENCODE GENDER
# ==================================================

data["Gender"] = data["Gender"].map({"male": 0, "female": 1}).astype(int)

# ==================================================
# FEATURES AND TARGET
# ==================================================

X = data.drop(
    columns=["User_ID", "Calories"]
)

y = data["Calories"]

print("\nFeatures Used:")
print(X.columns.tolist())

# ==================================================
# TRAIN TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(f"\nTraining Samples: {len(X_train)}")
print(f"Testing Samples : {len(X_test)}")

# ==================================================
# MODEL TRAINING
# ==================================================

print("\nTraining XGBoost Model...")

model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

print("Model Training Completed!")

# ==================================================
# EVALUATION
# ==================================================

predictions = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    predictions
)

mse = mean_squared_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)

print("\n" + "=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)

print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"R2   : {r2:.4f}")

# ==================================================
# FEATURE IMPORTANCE
# ==================================================

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop Important Features:")
print(feature_importance)

# ==================================================
# SAVE MODEL
# ==================================================

pickle.dump(
    model,
    open("calories_model.pkl", "wb")
)

print("\nModel Saved Successfully!")
print("File Created: calories_model.pkl")

# ==================================================
# SAVE METRICS REPORT
# ==================================================

report = f"""
Calories Burnt Prediction Model Report
======================================

Model Used:
XGBoost Regressor

Dataset Information
-------------------
Training Samples : {len(X_train)}
Testing Samples  : {len(X_test)}

Performance Metrics
-------------------
MAE  : {mae:.4f}
MSE  : {mse:.4f}
R2 Score : {r2:.4f}

Feature Importance
------------------
{feature_importance.to_string(index=False)}
"""

with open(
    "model_metrics.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

print("\nMetrics Report Saved!")
print("File Created: model_metrics.txt")

print("\nProject Training Completed Successfully!")
