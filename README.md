# Heart Disease Prediction App

## Link : https://heart-disease-prediction-py.streamlit.app/

A simple **Streamlit web application** that predicts the likelihood of heart disease based on patient health data.  
This project uses the **Heart Disease UCI dataset** and a **Random Forest Classifier** for prediction.

---

## ⚙️ Features
- Interactive sidebar inputs for patient health parameters.
- Predicts **risk of heart disease** (Yes/No) using a trained ML model.
- Shows prediction probability for better interpretation.
- Model is cached and reused to avoid retraining on every run.

---

## 📊 Dataset
The dataset (`heart.csv`) contains the following features:
- **age**: Age of the patient (years)  
- **sex**: 1 = Male, 0 = Female  
- **cp**: Chest pain type (0–3)  
- **trestbps**: Resting blood pressure (mm Hg)  
- **chol**: Serum cholesterol (mg/dl)  
- **fbs**: Fasting blood sugar > 120 mg/dl (1 = True, 0 = False)  
- **restecg**: Resting electrocardiographic results (0–2)  
- **thalach**: Maximum heart rate achieved  
- **exang**: Exercise-induced angina (1 = Yes, 0 = No)  
- **oldpeak**: ST depression induced by exercise relative to rest  
- **slope**: Slope of the ST segment (0–2)  
- **ca**: Number of major vessels (0–3)  
- **thal**: Thalassemia (0–3)  
- **target**: 1 = Heart disease present, 0 = Not present  

---

## 🚀 Getting Started

### 1️⃣ Clone this repository
```bash
git clone https://github.com/your-username/heart-disease-prediction.git
cd heart-disease-prediction
```

### 2️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Run the Streamlit app
```bash
streamlit run app.py
```

## 🛠️ Tech Stack
### Python
### Streamlit – Web framework
### Scikit-learn – Machine Learning
### Pandas, NumPy – Data handling
### Joblib – Model persistence
