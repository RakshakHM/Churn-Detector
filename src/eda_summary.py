import pandas as pd
import numpy as np

def perform_eda(df):
    """
    Performs basic Exploratory Data Analysis on the dataframe.
    """
    print("--- DATA OVERVIEW ---")
    print(df.info())
    
    print("\n--- SUMMARY STATISTICS (Numeric) ---")
    print(df.describe().T)
    
    print("\n--- SUMMARY STATISTICS (Categorical) ---")
    print(df.describe(include=['object']).T)
    
    print("\n--- MISSING VALUES ---")
    print(df.isnull().sum())
    
    print("\n--- TARGET DISTRIBUTION (Churn) ---")
    print(df['Churn'].value_counts(normalize=True) * 100)
    
    # Check for potential data type issues (common in this dataset)
    print("\n--- DATA TYPE CHECK (TotalCharges) ---")
    try:
        # Check if TotalCharges can be converted to numeric
        pd.to_numeric(df['TotalCharges'])
        print("TotalCharges is numeric-ready.")
    except Exception as e:
        print(f"TotalCharges check failed: {e}")
        # Identify how many rows have non-numeric characters (like spaces)
        non_numeric = df[pd.to_numeric(df['TotalCharges'], errors='coerce').isna()]['TotalCharges']
        print(f"Number of problematic rows in TotalCharges: {len(non_numeric)}")
        print(f"Unique values in problematic rows: {non_numeric.unique()}")

if __name__ == "__main__":
    df = pd.read_csv("data/raw_churn_data.csv")
    perform_eda(df)
