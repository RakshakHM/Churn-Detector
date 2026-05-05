import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def evaluate_models(X_test_path, y_test_path, model_paths):
    X_test = pd.read_csv(X_test_path)
    y_test = pd.read_csv(y_test_path).values.ravel()
    
    for model_name, path in model_paths.items():
        print(f"\n--- Evaluation for {model_name} ---")
        model = joblib.load(path)
        y_pred = model.predict(X_test)
        
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    MODELS = {
        "Random Forest": "models/rf_model.pkl",
        "XGBoost": "models/xgb_model.pkl"
    }
    evaluate_models("data/X_test.csv", "data/y_test.csv", MODELS)
