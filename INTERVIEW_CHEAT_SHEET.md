# 🚀 Customer Churn Prediction: Interview Cheat Sheet

### 1. The Business Problem
**Q: What were you trying to solve?**
**A:** Building a system to identify customers at risk of leaving (Churn). The goal is to maximize **Recall** so the marketing team can intervene with retention offers before it's too late.

### 2. Data Cleaning & Hidden Gotchas
**Q: Did you find any issues with the raw data?**
**A:** Yes. `TotalCharges` was stored as a string and contained hidden white spaces `" "`. I identified these as new customers (`tenure=0`) and imputed them with `0` rather than dropping them, preserving valuable data points.

### 3. Feature Engineering Strategy
**Q: What new features did you create?**
**A:** 
- **TotalServices:** Summed 6-8 binary service flags. This captures the customer's "ecosystem" depth. More services usually = lower churn.
- **TenureRanges:** Binned tenure into categories (New, Mid, Long-term). This helps tree-based models handle the exponentially higher churn risk in the first 12 months.

### 4. Handling Class Imbalance
**Q: How did you handle the 27% churn rate?**
**A:** I used two approaches:
1. **Algorithmic:** `class_weight='balanced'` in Random Forest.
2. **Data-Centric:** **SMOTE** (Synthetic Minority Over-sampling Technique) for the XGBoost pipeline. I only applied SMOTE to the *training* set to prevent data leakage and ensure an honest evaluation on the raw test set.

### 5. Why XGBoost vs. Random Forest?
**Q: Why use both?**
**A:** Random Forest (Bagging) provided a stable baseline. XGBoost (Boosting) was used for superior performance as it sequentially corrects errors. Ultimately, the **SMOTE + XGBoost** combination provided the highest **Recall (~78%)**, which is the primary business KPI.

### 6. The "Golden" Insight
**Q: What was the top predictor?**
**A:** **Contract_Month-to-month**. This tells the business that the lack of long-term commitment is the single biggest risk. The strategic recommendation is to offer discounts for shifting customers to 1 or 2-year contracts.
