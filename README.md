# 🔥 Calories Burnt Prediction & Biometric Analytics App

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.31+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Regression-008080?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

An end-to-end Machine Learning web application that predicts calories burned during exercise routines using multi-dimensional physiological and workout telemetry, powered by an optimized XGBoost Regressor.

---

## 🌟 Key Features

- **XGBoost Regression Architecture:** Trained on comprehensive workout and physiological telemetry (gender, age, height, weight, workout duration, heart rate, and body temperature).
- **Sub-50ms Cached Inference:** Model deserialization cached using Streamlit's `@st.cache_resource` decorator for low-latency interactive predictions.
- **Biometric Health Metrics:**
  - Automated **Body Mass Index (BMI)** calculator with WHO health classification tiers.
  - Dynamic **Metabolic Activity Level** classifier based on heart rate and workout duration.
- **Visual Analytics:** Interactive graphical distributions rendering telemetry benchmarks and calorie expenditure estimates.
- **Downloadable Prediction Reports:** Export structured summary reports for patient or athlete workout logs.

---

## 🛠️ Tech Stack & Architecture

- **Core Language:** Python 3.11+
- **Machine Learning & Modeling:** XGBoost, Scikit-Learn (Pipelines, Metrics)
- **Data Engineering:** Pandas, NumPy
- **Visualizations:** Matplotlib, Seaborn
- **Web Interface:** Streamlit (Wide-layout, multi-column interactive dashboard)
- **Model Serialization:** Pickle (`calories_model.pkl`)

---

## 📁 Project Directory Structure

```text
CaloriesBurntPrediction_App/
├── app.py              # Main Streamlit web application & GUI
├── train_model.py      # End-to-end training and serialization pipeline
├── calories_model.pkl  # Trained serialized XGBoost Regressor
├── requirements.txt    # Production dependency mapping
└── README.md           # Project documentation
```

---

## 🚀 Quickstart: Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/anurag004-coder/CaloriesBurntPrediction_App.git
cd CaloriesBurntPrediction_App
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. (Optional) Re-Train the Model
```bash
python train_model.py
```

### 4. Launch the Web Application
```bash
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

---

## 👨‍💻 Author

**Anurag Ashu**  
- **GitHub:** [@anurag004-coder](https://github.com/anurag004-coder)  
- **LinkedIn:** [anurag-ashu](https://www.linkedin.com/in/anurag-ashu-834837263)  
- **Portfolio:** [portfolio-website-anurag.vercel.app](https://portfolio-website-anurag.vercel.app/)
