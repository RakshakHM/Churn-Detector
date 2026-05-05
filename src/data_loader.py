import pandas as pd
import os
import requests

def load_churn_data(url: str, save_path: str):
    """
    Downloads the dataset from a URL and saves it to a local path.
    Returns the loaded DataFrame.
    """
    if not os.path.exists(save_path):
        print(f"Downloading dataset from {url}...")
        response = requests.get(url)
        if response.status_code == 200:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'wb') as f:
                f.write(response.content)
            print("Download complete.")
        else:
            raise Exception(f"Failed to download dataset. Status code: {response.status_code}")
    
    df = pd.read_csv(save_path)
    print(f"Dataset loaded successfully with {df.shape[0]} rows and {df.shape[1]} columns.")
    return df

if __name__ == "__main__":
    DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    SAVE_PATH = "data/raw_churn_data.csv"
    
    df = load_churn_data(DATA_URL, SAVE_PATH)
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
