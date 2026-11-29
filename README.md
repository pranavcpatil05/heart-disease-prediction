# Heart Disease Risk Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-orange?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.x-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

An end-to-end supervised machine learning project that predicts the likelihood of heart disease from patient clinical and lifestyle attributes. The repository demonstrates industry-standard data science practices, including modular notebook organization, leakage-free preprocessing, class imbalance mitigation, and threshold-aware model evaluation.

---

## Table of Contents
- [Problem Statement](#problem-statement)
- [Dataset Summary](#dataset-summary)
- [Repository Structure](#repository-structure)
- [Workflow & Methodology](#workflow--methodology)
- [Model Evaluation & Results](#model-evaluation--results)
- [Key Takeaways](#key-takeaways)
- [Installation & Usage](#installation--usage)
- [Future Improvements](#future-improvements)

---

## Problem Statement
Early identification of patients at risk for cardiovascular disease is essential for timely medical intervention. Given a clinical dataset with an **80% Negative (`No`) / 20% Positive (`Yes`)** class imbalance, the objective is to build, compare, and evaluate binary classification models while prioritizing **Recall** and **ROC-AUC** to minimize false negatives (missed positive cases).

---

## Dataset Summary
* **Records:** 10,000 patients
* **Features:** 20 clinical and lifestyle variables
  * **Numerical (9):** `Age`, `Blood Pressure`, `Cholesterol Level`, `BMI`, `Sleep Hours`, `Triglyceride Level`, `Fasting Blood Sugar`, `CRP Level`, `Homocysteine Level`
  * **Ordinal Categorical (4):** `Exercise Habits`, `Stress Level`, `Sugar Consumption`, `Alcohol Consumption` (`None`, `Low`, `Medium`, `High`)
  * **Binary Categorical (7):** `Gender`, `Smoking`, `Family Heart Disease`, `Diabetes`, `High Blood Pressure`, `Low HDL Cholesterol`, `High LDL Cholesterol`
* **Target Variable:** `Heart Disease Status` (`0` = No [80%], `1` = Yes [20%])

---

## Repository Structure
```text
heart-disease-prediction/
├── Data/
│   ├── heart_disease.csv              # Original raw dataset
│   ├── heart_disease_cleaned.csv      # Cleaned dataset post-EDA
│   ├── x_train_processed.csv          # Encoded & scaled training features
│   ├── x_test_processed.csv           # Encoded & scaled test features
│   ├── y_train_processed.csv          # Training target labels
│   └── y_test_processed.csv           # Test target labels
├── Models/
│   ├── logestic_regression.pkl        # Serialized Logistic Regression model
│   ├── random_forest.pkl              # Serialized Random Forest model
│   └── xgboost.pkl                    # Serialized XGBoost model
├── Notebooks/
│   ├── 01_eda.ipynb                   # Data inspection, cleaning & distribution analysis
│   ├── 02_model_building.ipynb        # Train-test split, encoding, scaling & model training
│   └── 03_model_evaluation.ipynb      # Metrics comparison, Confusion Matrices & ROC-AUC
├── .gitignore
├── requirements.txt
└── README.md 
```
---

## Workflow & Methodology

### 1. Exploratory Data Analysis & Cleaning (`Notebooks/01_eda.ipynb`)
* Audited missing values, data types, and feature distributions across all 10,000 rows.
* Fixed string-parsing behavior in `Alcohol Consumption` so `"None"` is preserved as a valid ordinal category rather than parsed as `NaN`.
* Verified that all continuous clinical metrics fall within clean, bounded ranges without extreme outliers.

### 2. Preprocessing & Model Training (`Notebooks/02_model_building.ipynb`)
* **Leakage Prevention:** Executed an 80/20 stratified `train_test_split` *before* fitting any encoders or scalers.
* **Imputation & Encoding:**
  * Applied `SimpleImputer` for minimal missing entries.
  * Used `OrdinalEncoder` with explicit rank order for ordered lifestyle features (`Exercise Habits`, `Stress Level`, `Sugar Consumption`, `Alcohol Consumption`).
  * Used `OneHotEncoder(drop="if_binary", sparse_output=False)` for binary indicators.
* **Feature Scaling:** Fitted `MinMaxScaler` strictly on `X_train` and transformed `X_test` to align continuous values onto `[0, 1]`.
* **Imbalance-Aware Model Training:**
  * **Logistic Regression:** `class_weight="balanced"`, `max_iter=1000`, `random_state=42`
  * **Random Forest:** `n_estimators=200`, `class_weight="balanced"`, `random_state=42`
  * **XGBoost:** `scale_pos_weight=4` (matching the 4:1 negative-to-positive ratio), `eval_metric="logloss"`, `random_state=42`
* Persisted all trained models and processed datasets using `joblib` and CSV exports for modular evaluation.

### 3. Model Evaluation (`Notebooks/03_model_evaluation.ipynb`)
* Evaluated all three models on the unseen test set (`2,000` samples) across **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**.
* Generated per-model **Confusion Matrices** and a combined **ROC Curve** comparison plot.

---

## Model Evaluation & Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.5040 | 0.1810 | **0.4200** | **0.2530** | 0.4689 |
| **Random Forest** *(default 0.50 cutoff)* | 0.7960 | 0.0000 | 0.0000 | 0.0000 | 0.4952 |
| **XGBoost** | 0.6990 | **0.1976** | 0.1650 | 0.1798 | **0.4971** |

*(Note: Lowering Random Forest's probability decision threshold from `0.50` to `~0.22` aligns predictions with the 20% positive base rate and resolves zero minority-class recall.)*

---

## Key Takeaways
1. **Why Accuracy Alone Fails on Imbalanced Data:** With an 80/20 class split, Random Forest reached `79.6%` accuracy by predicting `No` for almost every patient—yielding `0.00` recall. Evaluating **Recall**, **F1-Score**, and **Confusion Matrices** exposed this immediately.
2. **Impact of Class Weighting & Threshold Tuning:** Applying `class_weight="balanced"` allowed Logistic Regression to capture **42.0%** of positive heart disease cases, while probability threshold tuning provides direct control over the Precision–Recall trade-off for clinical screening.
3. **Dataset Signal Diagnosis:** Consistent `~0.47–0.50` ROC-AUC scores across linear, bagging, and gradient-boosted models demonstrate weak statistical correlation between input features and the target label in this synthetic dataset.

---

## Installation & Usage

1. **Clone the repository:**
   `git clone https://github.com/PranavPatil/heart-disease-prediction.git && cd heart-disease-prediction`

2. **Create and activate a virtual environment:**
   - Windows (Command Prompt): `python -m venv venv && venv\Scripts\activate`
   - Linux / macOS / Git Bash: `python -m venv venv && source venv/bin/activate`

3. **Install dependencies:**
   `pip install -r requirements.txt`

4. **Run the notebooks sequentially:**
   Launch Jupyter or VS Code, select the `venv` Python kernel, and run:
   1. `Notebooks/01_eda.ipynb`
   2. `Notebooks/02_model_building.ipynb`
   3. `Notebooks/03_model_evaluation.ipynb`

---

## Future Improvements
* Wrap preprocessing and modeling steps into a unified Scikit-learn `Pipeline` / `ColumnTransformer` for single-artifact deployment.
* Perform systematic hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`) optimizing specifically for `recall` or `roc_auc`.
* Build an interactive Streamlit web app to test real-time patient risk predictions.