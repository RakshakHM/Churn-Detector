import pandas as pd
import joblib
from xgboost import XGBClassifier

def train_xgboost(X_train_path, y_train_path, model_save_path):
    """
    Trains an XGBoost classifier and saves the model.
    """
    X_train = pd.read_csv(X_train_path)
    y_train = pd.read_csv(y_train_path).values.ravel()
    
    xgb_model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    print("Training XGBoost...")
    xgb_model.fit(X_train, y_train)
    joblib.dump(xgb_model, model_save_path)
    print(f"Model saved to {model_save_path}")
    return xgb_model

if __name__ == "__main__":
    train_xgboost("data/X_train.csv", "data/y_train.csv", "models/xgb_model.pkl")
