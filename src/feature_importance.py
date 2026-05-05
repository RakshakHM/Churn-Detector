import pandas as pd
import joblib

def plot_feature_importance(model_path, feature_names, top_n=10):
    model = joblib.load(model_path)
    importances = model.feature_importances_
    feat_importances = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feat_importances = feat_importances.sort_values(by='Importance', ascending=False).head(top_n)
    print("\n--- TOP 10 FEATURES DRIVING CHURN ---")
    print(feat_importances)

if __name__ == "__main__":
    X_train = pd.read_csv("data/X_train.csv")
    plot_feature_importance("models/xgb_smote_model.pkl", X_train.columns)
