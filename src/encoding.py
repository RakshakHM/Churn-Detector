import pandas as pd

def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encodes categorical features using Mapping and One-Hot Encoding.
    """
    df_encoded = df.copy()
    
    # 1. Binary Mapping (Label Encoding)
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        df_encoded[col] = df_encoded[col].map({'Yes': 1, 'No': 0})
    
    # gender is categorical but binary
    df_encoded['gender'] = df_encoded['gender'].map({'Female': 1, 'Male': 0})
    
    # 2. One-Hot Encoding for Multi-class
    multi_class_cols = [
        'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
        'Contract', 'PaymentMethod'
    ]
    # We use get_dummies here for ease of Step 5/11 features, 
    # but in Step 7+ we will discuss Pipeline best practices.
    df_encoded = pd.get_dummies(df_encoded, columns=multi_class_cols, drop_first=True)
    
    print(f"Encoding complete. New Shape: {df_encoded.shape}")
    return df_encoded

if __name__ == "__main__":
    df = pd.read_csv("data/cleaned_churn_data.csv")
    encoded_df = encode_features(df)
    encoded_df.to_csv("data/encoded_churn_data.csv", index=False)
