import pandas as pd

PROCESSED_PATH = "data/processed/titanic_cleaned_100k.csv"

def clean_data(df):
    print("🔄 Cleaning started")

    df["Age"].fillna(df["Age"].mean(), inplace=True)

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

    df.drop_duplicates(inplace=True)

    df.to_csv(PROCESSED_PATH, index=False)

    print("✅ Cleaning Done & Saved")
    return df
if __name__ == "__main__":
    # Example usage (this part can be removed if not needed)
    from data_loader import load_data
    raw_df = load_data()
    clean_data(raw_df)