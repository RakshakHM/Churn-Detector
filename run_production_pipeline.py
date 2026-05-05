import pandas as pd
import os
from src.data_loader import load_churn_data
from src.data_cleaning import clean_data
from src.encoding import encode_features
from src.feature_engineering import engineer_features
from src.split_data import split_churn_data
from src.imbalance_handler import handle_imbalance_and_train
from src.evaluation import evaluate_models

def run_production_pipeline():
    print("--- 🚀 STARTING PRODUCTION CHURN PIPELINE ---")
    
    # 1. Load Data
    DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    RAW_PATH = "data/raw_churn_data.csv"
    df = load_churn_data(DATA_URL, RAW_PATH)
    
    # 2. Clean & Preprocess
    df_cleaned = clean_data(df)
    df_encoded = encode_features(df_cleaned)
    
    # 3. Feature Engineering
    df_final = engineer_features(df_encoded)
    FINAL_DATA_PATH = "data/production_data.csv"
    df_final.to_csv(FINAL_DATA_PATH, index=False)
    
    # 4. Split
    X_train, X_test, y_train, y_test = split_churn_data(FINAL_DATA_PATH)
    X_train.to_csv("data/X_train.csv", index=False)
    X_test.to_csv("data/X_test.csv", index=False)
    y_train.to_csv("data/y_train.csv", index=False)
    y_test.to_csv("data/y_test.csv", index=False)
    
    # 5. Train & Handle Imbalance
    MODEL_PATH = "models/production_xgb_model.pkl"
    handle_imbalance_and_train("data/X_train.csv", "data/y_train.csv", MODEL_PATH)
    
    # 6. Evaluate
    MODELS = {"Final Production Model (XGB+SMOTE)": MODEL_PATH}
    evaluate_models("data/X_test.csv", "data/y_test.csv", MODELS)
    
    print("\n--- ✅ PIPELINE COMPLETE: All artifacts saved in /data and /models ---")

if __name__ == "__main__":
    run_production_pipeline()
