import os
import pandas as pd

DATA_PATH = "data/processed/titanic_cleaned_100k.csv"
OUTPUT_PATH = "data/processed/titanic_final_100k.csv"


def create_features(df):
    print("✅ Feature Engineering Started...")

    # ✅ Family Size Feature
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    # ✅ Fare per Person Feature
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]

    # ✅ Age Group Feature
    df["AgeGroup"] = df["Age"].apply(lambda x: 0 if x < 18 else 1 if x < 60 else 2)

    print("✅ Feature Engineering Completed Successfully!")
    return df


# ✅ ✅ ✅ AUTO EXECUTION BLOCK (AB FILE DIRECT RUN HOGI ✅)
if __name__ == "__main__":

    print("🔄 Loading Cleaned Dataset for Feature Engineering...")

    if not os.path.exists(DATA_PATH):
        print("❌ Cleaned dataset not found!")
        print("👉 Pehle ye command run karo:")
        print("python main.py")
    else:
        df = pd.read_csv(DATA_PATH)
        df = create_features(df)
        df.to_csv(OUTPUT_PATH, index=False)

        print("✅ Final Feature Engineered file saved at:")
        print(OUTPUT_PATH)
import os
import pandas as pd