import pandas as pd

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates new predictive features to improve model performance.
    """
    df_fe = df.copy()
    
    # 1. Total Number of Services
    service_cols = [
        'PhoneService', 'MultipleLines_Yes', 'OnlineSecurity_Yes', 
        'OnlineBackup_Yes', 'DeviceProtection_Yes', 'TechSupport_Yes',
        'StreamingTV_Yes', 'StreamingMovies_Yes'
    ]
    existing_services = [c for c in service_cols if c in df_fe.columns]
    df_fe['TotalServices'] = df_fe[existing_services].sum(axis=1)
    
    # 2. Tenure Binning
    df_fe['TenureRange'] = pd.cut(
        df_fe['tenure'], 
        bins=[0, 12, 24, 48, 72], 
        labels=['0-1yr', '1-2yr', '2-4yr', '4-6yr'],
        include_lowest=True
    )
    df_fe = pd.get_dummies(df_fe, columns=['TenureRange'], drop_first=True)
    
    print(f"Feature Engineering complete. New Shape: {df_fe.shape}")
    return df_fe

if __name__ == "__main__":
    df = pd.read_csv("data/encoded_churn_data.csv")
    fe_df = engineer_features(df)
    fe_df.to_csv("data/engineered_churn_data.csv", index=False)
