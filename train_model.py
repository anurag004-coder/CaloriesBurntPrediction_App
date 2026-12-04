from pathlib import Path
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REPO_ROOT = Path(__file__).resolve().parent
DATA_FALLBACK = Path(r"D:\calories_burnt_prediction_app")

cal_path = REPO_ROOT / "calories.csv" if (REPO_ROOT / "calories.csv").exists() else DATA_FALLBACK / "calories.csv"
ex_path = REPO_ROOT / "exercise.csv" if (REPO_ROOT / "exercise.csv").exists() else DATA_FALLBACK / "exercise.csv"

calories = pd.read_csv(cal_path)
exercise = pd.read_csv(ex_path)

data = pd.concat([exercise, calories["Calories"]], axis=1)
data["Gender"] = data["Gender"].map({"male": 0, "female": 1}).astype(int)

X = data.drop(columns=["User_ID", "Calories"])
y = data["Calories"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"Train={len(X_train)}, Test={len(X_test)}, MAE={mae:.4f}, MSE={mse:.4f}, R2={r2:.4f}")

feature_importance = (
    pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_})
    .sort_values(by="Importance", ascending=False)
)
print(feature_importance.to_string(index=False))

# Serialize with joblib (only load serialized model artifacts from trusted sources)
model_out = REPO_ROOT / "calories_model.joblib"
joblib.dump(model, model_out)

docs_dir = REPO_ROOT / "docs"
docs_dir.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(7, 4))
ordered = feature_importance.sort_values("Importance", ascending=True)
ax.barh(ordered["Feature"], ordered["Importance"], color="#E4572E")
ax.set_xlabel("XGBoost Gain Feature Importance")
ax.set_title("Calorie Expenditure Model — Feature Importance (80/20 Split)")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(docs_dir / "feature_importance.png", dpi=160)
plt.close(fig)

report = f"""Calories Burnt Prediction Model Report
======================================

Model Used: XGBoost Regressor (n_estimators=300, learning_rate=0.05, max_depth=5)
Training Samples : {len(X_train)} (80%)
Testing Samples  : {len(X_test)} (20%)

Performance Metrics (Held-Out Test Split, N={len(X_test)})
---------------------------------------------------------
MAE      : {mae:.4f} kcal
MSE      : {mse:.4f}
R2 Score : {r2:.4f}

Feature Importance
------------------
{feature_importance.to_string(index=False)}
"""
(REPO_ROOT / "model_metrics.txt").write_text(report, encoding="utf-8")
