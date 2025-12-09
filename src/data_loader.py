import pandas as pd
import os

RAW_PATH = "data/raw/titanic_raw_100k.csv"

def load_data():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError("Raw dataset not found")

    df = pd.read_csv(RAW_PATH)
    print("✅ Data Loaded Successfully")
    print(df.head())
    print("\nShape:", df.shape)
    return df
if __name__ == "__main__":
    load_data()