# 🏥 Patient 30-Day Readmission Risk Analysis

> Predictive analysis of hospital readmission risk across 1,000 patients — using Python and Machine Learning to identify the key drivers of early readmission.

---

## 📌 Project Overview

Hospital readmissions within 30 days are one of the biggest cost and quality challenges in healthcare. This project analyzes patient data to identify which factors drive readmission risk, visualize patterns across diagnoses and demographics, and build a predictive model that achieved 89% accuracy using Random Forest.

This is the kind of analysis used by hospital quality teams, pharma outcomes departments, and health insurance providers to reduce costs and improve patient care.

---

## 🎯 Business Questions Answered

- Which diagnoses carry the highest 30-day readmission risk?
- Does age significantly impact readmission likelihood?
- How does length of stay relate to readmission?
- Which combination of diagnosis and discharge type is highest risk?
- What are the most important predictors of readmission?

---

## 📊 Key Findings

- **Heart Failure** has the highest readmission rate among all diagnoses
- Patients aged **71–85** are significantly more likely to be readmitted
- **Previous admissions** is the single strongest predictor of readmission (ML model)
- Patients discharged **Against Medical Advice (AMA)** show the highest risk across all diagnoses
- Random Forest model achieved **89% accuracy** on test data

---

## 📈 Visualizations

### 1. Readmission Rate by Diagnosis
![Diagnosis](r1_by_diagnosis.png)

### 2. Readmission Rate by Age Group
![Age](r2_by_age.png)

### 3. Length of Stay — Readmitted vs Not
![LOS](r3_length_of_stay.png)

### 4. Risk Heatmap — Diagnosis vs Discharge Type
![Heatmap](r4_risk_heatmap.png)

### 5. Feature Importance (Random Forest)
![Features](r5_feature_importance.png)

---

## 🤖 Machine Learning Model

| Detail | Value |
|---|---|
| Model | Random Forest Classifier |
| Training split | 80% train / 20% test |
| Accuracy | **89%** |
| Top predictor | Previous admissions |

---

## 🛠️ Tools & Libraries

- **Python 3**
- **Pandas & NumPy** — data processing
- **Scikit-learn** — Random Forest model, train/test split, evaluation
- **Matplotlib & Seaborn** — visualizations

---

## 🚀 How to Run

```bash
git clone https://github.com/AntoineWagdi/patient-readmission-analysis.git
pip install pandas numpy matplotlib seaborn scikit-learn
python readmission_analysis.py
```

---

## 💼 About the Author

**Antoine Wagdi** — Pharma Commercial Consultant & Data Analyst, 13+ years across Gulf and MENA. PMP certified. Based in Dubai.

🔗 [Upwork Profile](#) | 📧 antoinewagdi@gmail.com | 🌍 Dubai, UAE
