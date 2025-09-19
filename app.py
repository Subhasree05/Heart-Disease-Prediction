# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# -------------------
# Load or Train Model
# -------------------
@st.cache_resource
def load_model():
    if os.path.exists("heart_model.pkl"):
        model = joblib.load("heart_model.pkl")
    else:
        
        df = pd.read_csv("./heart_disease_data.csv")  
        X = df.drop("target", axis=1)
        y = df["target"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)

        # Save model
        joblib.dump(model, "heart_model.pkl")
    return model

model = load_model()

# -------------------
# Streamlit UI
# -------------------
st.title("Heart Disease Prediction App")

st.write("Enter patient details in the sidebar to predict heart disease risk.")

# Sidebar inputs
age = st.sidebar.number_input("Age", 20, 100, 50)
sex = st.sidebar.selectbox("Sex (1 = Male, 0 = Female)", [0, 1])
cp = st.sidebar.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
trestbps = st.sidebar.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
chol = st.sidebar.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)
fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False)", [0, 1])
restecg = st.sidebar.selectbox("Resting ECG (0-2)", [0, 1, 2])
thalach = st.sidebar.number_input("Max Heart Rate Achieved", 70, 220, 150)
exang = st.sidebar.selectbox("Exercise Induced Angina (1 = Yes, 0 = No)", [0, 1])
oldpeak = st.sidebar.number_input("Oldpeak (ST Depression)", 0.0, 10.0, 1.0, step=0.1)
slope = st.sidebar.selectbox("Slope of ST Segment (0-2)", [0, 1, 2])
ca = st.sidebar.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3])
thal = st.sidebar.selectbox("Thalassemia (0 = Normal, 1 = Fixed Defect, 2 = Reversible Defect, 3 = Unknown)", [0, 1, 2, 3])

# Collect inputs
features = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                      thalach, exang, oldpeak, slope, ca, thal]])

# Prediction
if st.sidebar.button("Predict"):
    prediction = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1]

    if prediction == 1:
        st.error(f"🚨 High chance of Heart Disease (Probability: {prob:.2f})")
    else:
        st.success(f"✅ Low chance of Heart Disease (Probability: {prob:.2f})")
