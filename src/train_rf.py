import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

def train_random_forest(X_train_path, y_train_path, model_save_path):
    """
    Trains a Random Forest classifier and saves the model.
    """
    X_train = pd.read_csv(X_train_path)
    y_train = pd.read_csv(y_train_path).values.ravel()
    
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    print("Training Random Forest...")
    rf_model.fit(X_train, y_train)
    joblib.dump(rf_model, model_save_path)
    print(f"Model saved to {model_save_path}")
    return rf_model

if __name__ == "__main__":
    train_random_forest("data/X_train.csv", "data/y_train.csv", "models/rf_model.pkl")
