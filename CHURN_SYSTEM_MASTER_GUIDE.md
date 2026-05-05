# 🏆 PRODUCTION-LEVEL CUSTOMER CHURN PREDICTION SYSTEM: MASTER GUIDE

This guide contains the complete step-by-step breakdown of the Customer Churn Prediction system, including the logic, the production rationale, and the modular code.

---

## STEP 1: LOAD DATASET
**What:** Created a modular directory structure and a script to programmatically download the Telco Churn dataset.
**Why:** Reliability and reproducibility. Automated loaders ensure you can always fetch the latest data snapshot without manual work.

```python
import pandas as pd
import requests
import os

def load_churn_data(url: str, save_path: str):
    if not os.path.exists(save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        response = requests.get(url)
        with open(save_path, 'wb') as f:
            f.write(response.content)
    return pd.read_csv(save_path)
```

---

## STEP 2: DATA UNDERSTANDING (EDA)
**What:** Automated a profiling script to inspect schemas and distributions.
**Why:** Found hidden data type errors (TotalCharges as string) and recognized the 27% class imbalance early.

---

## STEP 3: DATA CLEANING
**What:** Handled hidden nulls (empty spaces in TotalCharges) and dropped high-cardinality columns (CustomerID).
**Why:** Garbage in = Garbage out. ML models cannot handle strings or noise in numeric fields.

```python
def clean_data(df):
    df_cleaned = df.copy()
    df_cleaned['TotalCharges'] = pd.to_numeric(df_cleaned['TotalCharges'], errors='coerce').fillna(0)
    df_cleaned.drop(columns=['customerID'], inplace=True)
    return df_cleaned
```

---

## STEP 4: ENCODING
**What:** Applied Label Encoding for binary features and One-Hot Encoding for multi-class features.
**Why:** Prevents the "Ranking Trap" where the model might think InternetService "DSL" is better than "Fiber" simply because of a number (1 vs 2).

---

## STEP 5: FEATURE ENGINEERING
**What:** Created 'TotalServices' (complexity of customer ecosystem) and 'TenureRange' (binning).
**Why:** New features capture human behavior patterns that raw data hides. High "service depth" is a known churn preventer.

---

## STEP 6: TRAIN-TEST SPLIT
**What:** 80/20 split using **Stratification**.
**Why:** Stratification ensures the 27% churn rate is perfectly preserved in both the training and test sets, making evaluation fair.

---

## STEP 7 & 8: MODELING (RANDOM FOREST VS XGBOOST)
**What:** Trained a Bagging (RF) and a Boosting (XGB) ensemble.
**Why:** RF gives a stable baseline; XGBoost corrects its own errors sequentially for maximum performance.

---

## STEP 9: EVALUATION
**What:** Focused on Precision, Recall, and F1-Score instead of Accuracy.
**Why:** Accuracy is misleading on imbalanced data. Recall is the primary goal—catching every churner.

---

## STEP 10: HANDLING IMBALANCE (SMOTE)
**What:** Used SMOTE to create synthetic churn cases for the training set.
**Why:** Forces the model to learn the minority class perfectly without duplicating existing rows (overfitting).

---

## STEP 11: FEATURE IMPORTANCE
**What:** Extracted the drivers behind the model.
**Why:** For the business, knowing "WHAY" (Month-to-month contracts) is as valuable as "WHO" is churning.

---

## STEP 12: FINAL INSIGHTS
**Conclusion:** The **XGBoost + SMOTE** model is the production winner due to its superior **Recall (~78%)**. The core recommendation for the business: Transition Month-to-month customers to long-term contracts.

---

## BONUS: MASTER ORCHESTRATION PIPELINE
**Why:** In production, you run a single script, not 12 separate files.

```python
def run_production_pipeline():
    # Load -> Clean -> Encode -> FE -> SMOTE -> Train -> Evaluate
    # (Full implementation in run_production_pipeline.py)
```
