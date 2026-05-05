import pandas as pd
from sklearn.model_selection import train_test_split

def split_churn_data(file_path: str, target_col: str = 'Churn'):
    """
    Splits the data into training and testing sets with stratification.
    """
    df = pd.read_csv(file_path)
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.20, 
        random_state=42, 
        stratify=y
    )
    
    print(f"Split complete.")
    print(f"Train set size: {X_train.shape[0]} | Test set size: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split_churn_data("data/engineered_churn_data.csv")
    X_train.to_csv("data/X_train.csv", index=False)
    X_test.to_csv("data/X_test.csv", index=False)
    y_train.to_csv("data/y_train.csv", index=False)
    y_test.to_csv("data/y_test.csv", index=False)
