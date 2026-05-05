import pandas as pd
import numpy as np

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the raw churn dataset for production modeling.
    """
    df_cleaned = df.copy()
    
    # 1. Handle TotalCharges (Convert to numeric + handle missing)
    df_cleaned['TotalCharges'] = pd.to_numeric(df_cleaned['TotalCharges'], errors='coerce')
    df_cleaned['TotalCharges'] = df_cleaned['TotalCharges'].fillna(0)
    
    # 2. Drop high cardinality/unnecessary columns
    if 'customerID' in df_cleaned.columns:
        df_cleaned.drop(columns=['customerID'], inplace=True)
        
    print(f"Cleaning complete. Shape: {df_cleaned.shape}")
    return df_cleaned

if __name__ == "__main__":
    df = pd.read_csv("data/raw_churn_data.csv")
    cleaned_df = clean_data(df)
    cleaned_df.to_csv("data/cleaned_churn_data.csv", index=False)
