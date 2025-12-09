from src.data_loader import load_data
from src.data_cleaner import clean_data
from src.eda import perform_eda
from src.feature_engineering import create_features
from src.model import train_model


def run_pipeline():

    print("\n==============================")
    print("🚀 TITANIC DATA SCIENCE PIPELINE STARTED")
    print("==============================\n")

    # ✅ Step 1: Load Data
    df = load_data()

    # ✅ Step 2: Clean Data
    df = clean_data(df)

    # ✅ Step 3: Feature Engineering
    df = create_features(df)

    # ✅ Save feature engineered file for Power BI
    df.to_csv("data/processed/titanic_final_100k.csv", index=False)

    # ✅ Step 4: EDA
    perform_eda(df)

    # ✅ Step 5: Model Training
    train_model(df)

    print("\n==============================")
    print("✅ FULL PIPELINE COMPLETED SUCCESSFULLY")
    print("✅ Power BI Ready File: data/processed/titanic_final_100k.csv")
    print("==============================\n")


if __name__ == "__main__":
    run_pipeline()