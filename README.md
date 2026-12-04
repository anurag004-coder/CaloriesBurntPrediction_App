# Calorie Expenditure Prediction Engine

Interactive Streamlit regression app predicting exercise calorie burn (`kcal`) from seven biometric and workout inputs using an XGBoost Regressor.

![XGBoost Gain Feature Importance on 80/20 split](docs/feature_importance.png)

## Live demo

- **Status:** Ready for Streamlit Community Cloud (`TODO`: connect GitHub repo on [share.streamlit.io](https://share.streamlit.io) with main file `app.py` to publish the live URL).

## Problem

Linear heart-rate calorie formulas fail to capture non-linear physiological interactions across exercise duration, heart rate, body temperature, age, weight, height, and biological sex.

## Approach

Merged the `exercise.csv` and `calories.csv` telemetry records (`15,000` samples), encoded biological sex, and trained an XGBoost Regressor (`n_estimators=300`, `learning_rate=0.05`, `max_depth=5`, `random_state=42`) on an 80/20 stratified-free random split (`12,000` train / `3,000` test). Serialized the model with `joblib` (`calories_model.joblib`) cached in Streamlit via `@st.cache_resource` alongside WHO BMI stratification and downloadable workout reports.

> **Security notice:** `joblib.load` deserializes binary artifacts containing Python/NumPy state. Only load `calories_model.joblib` files from trusted local training runs or verified repository commits.

## Results

Measured directly via [`train_model.py`](train_model.py) on the **held-out 20% test split (`N = 3,000` samples; training set `N = 12,000` samples)**:

| Metric | Measured Value |
|---|---:|
| Mean Absolute Error (MAE) | **1.2248 kcal** |
| Mean Squared Error (MSE) | 3.0385 |
| Coefficient of Determination ($R^2$) | **0.9992** |

*(Note: An earlier Jupyter notebook baseline in `ml_projects` with default hyperparameters recorded `MAE = 1.48 kcal` on the same 80/20 split.)*

### Top Features (`XGBRegressor.feature_importances_`)

| Feature | Importance |
|---|---:|
| `Duration` | 0.9028 |
| `Heart_Rate` | 0.0536 |
| `Age` | 0.0242 |
| `Gender` | 0.0147 |
| `Weight` | 0.0044 |
| `Body_Temp` | 0.0002 |
| `Height` | 0.0001 |

## Architecture

1. **Data Merge & Split:** Joins physiological telemetry with calorie targets (`15,000` total rows) and splits 80/20 (`12,000` / `3,000`).
2. **Training & Serialization:** Fits XGBoost Regressor, writes `model_metrics.txt` + `docs/feature_importance.png`, and saves `calories_model.joblib`.
3. **Streamlit Inference UI:** Validates physiological input bounds, computes WHO BMI, predicts `kcal`, and exports `.txt` reports.

## Tech stack

- **Language & ML:** Python 3.11+, XGBoost (`3.2.0`), Scikit-Learn (`1.8.0`), Joblib (`1.5.3`)
- **Data & Plotting:** Pandas (`3.0.3`), NumPy (`2.4.6`), Matplotlib (`3.10.9`), Seaborn (`0.13.2`)
- **Frontend:** Streamlit (`1.58.0`)

## Run locally

**Prerequisites:** Python 3.11+

```bash
git clone https://github.com/anurag004-coder/CaloriesBurntPrediction_App.git
cd CaloriesBurntPrediction_App

cp .env.example .env
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Launch Streamlit app (http://localhost:8501)
streamlit run app.py

# Optional: re-train with calories.csv and exercise.csv in project root
python train_model.py
```

## Limitations and future work

- Predictions reflect correlations in the public Kaggle 15,000-sample synthetic/lab exercise dataset (`Duration` accounts for >90% of gain) and may not generalize accurately to athletes or clinical populations outside `10–100` age / standard indoor workouts.
- Body temperature input exhibits low feature variance relative to real metabolic indirect calorimetry; incorporating VO2 max or accelerometer features would improve out-of-distribution robustness.
- Raw `calories.csv` and `exercise.csv` datasets are excluded via `.gitignore` and must be downloaded locally before running `train_model.py`.
