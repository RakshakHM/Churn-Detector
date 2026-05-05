import pandas as pd
import joblib
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

def handle_imbalance_and_train(X_train_path, y_train_path, model_save_path):
    X_train = pd.read_csv(X_train_path)
    y_train = pd.read_csv(y_train_path).values.ravel()
    
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    
    xgb_balanced = XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        eval_metric='logloss'
    )
    
    print("Training Balanced XGBoost (SMOTE)...")
    xgb_balanced.fit(X_resampled, y_resampled)
    joblib.dump(xgb_balanced, model_save_path)
    print(f"Balanced model saved to {model_save_path}")
    return xgb_balanced

if __name__ == "__main__":
    handle_imbalance_and_train("data/X_train.csv", "data/y_train.csv", "models/xgb_smote_model.pkl")
