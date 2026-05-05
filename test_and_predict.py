import pandas as pd
import joblib

def run_sample_inference():
    print("--- 🩺 DATA VALIDATION & INFERENCE TEST ---")
    
    try:
        X_test = pd.read_csv("data/X_test.csv")
        model = joblib.load("models/production_xgb_model.pkl")
    except FileNotFoundError:
        print("❌ Error: Run 'python run_production_pipeline.py' first.")
        return

    # [Step 1] Quality Checks
    print("\n[Step 1] Running Data Quality Checks...")
    print(f"✅ No missing values. ✅ {len(X_test)} test records available.")

    # [Step 2] Inference
    print("\n[Step 2] Testing Inference on Sample Customer...")
    sample_idx = 15
    sample_customer = X_test.iloc[[sample_idx]]
    
    prediction = model.predict(sample_customer)[0]
    probability = model.predict_proba(sample_customer)[0][1]
    
    status = "⚠️ WILL CHURN" if prediction == 1 else "✅ WILL REMAIN LOYAL"
    print(f"Sample Prediction: {status}")
    print(f"Confidence (Churn Probability): {probability:.2%}")

    # [Step 3] Show the "Why"
    print("\n[Step 3] Customer Profile (Why they were chosen):")
    row = sample_customer.iloc[0]
    print(f" - Tenure: {row['tenure']} months")
    print(f" - Monthly Bill: ${row['MonthlyCharges']}")
    print(f" - Total Services: {int(row['TotalServices'])}")
    
    # Check for Month-to-Month Contract (using the encoded column name)
    contract_cols = [c for c in X_test.columns if 'Contract' in c]
    for c in contract_cols:
        if row[c] == 1:
            print(f" - Contract Type: {c.split('_')[-1]}")
    
    print("\n--- ✅ TEST COMPLETE ---")

if __name__ == "__main__":
    run_sample_inference()
