# Chronic Kidney Disease Prediction

## Overview
This project aims to predict Chronic Kidney Disease (CKD) using machine learning techniques applied to real medical data.  
The goal is to support early diagnosis by classifying patients as CKD or non-CKD based on clinical measurements.

---

## Dataset
- Source: Kaggle – Chronic Kidney Disease Dataset  
- Link: https://www.kaggle.com/datasets/mansoordaku/ckdisease  
- Number of Records: 400 patient records  
- Number of Features: 26 medical attributes  
- Data Types: Numerical and categorical features  
- Target Variable: Classification (CKD / Not CKD)

The dataset contains real-world medical data with missing values and slight class imbalance.  
These issues were handled during the data preprocessing stage before model training.

---

## Data Preprocessing
The following preprocessing steps were applied:
- Removal of unnecessary columns  
- Cleaning and encoding of the target variable  
- Conversion of incorrect data types to numerical values  
- Handling missing values:
  - Numerical features filled with median values  
  - Categorical features filled with the most frequent value  
- One-hot encoding for categorical variables  

---

## Machine Learning Models
The following models were implemented:
- Logistic Regression  
- Naive Bayes  
- K-Means Clustering  

---

## Model Evaluation
Model performance was evaluated using:
- Accuracy  
- Precision  
- Recall  
- F1-score  
- Confusion Matrix  
- ROC Curve and AUC  
- Silhouette Score (for K-Means)

---

## Streamlit Application
An interactive Streamlit web application was developed to:
- Explore the dataset  
- Visualize model performance  
- Compare supervised learning models  
- Predict CKD risk interactively  

---

## Conclusion
Logistic Regression achieved the best overall performance in terms of accuracy and interpretability.  
Naive Bayes performed well as a baseline model, while K-Means was useful for exploratory analysis.

---

## Technologies Used
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Streamlit
