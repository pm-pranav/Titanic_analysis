import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import os


CHART_PATH = "outputs/charts/"
DATA_PATH = "data/processed/titanic_cleaned_100k.csv"


def perform_eda(df):
    print("\n==============================")
    print("✅ EXPLORATORY DATA ANALYSIS STARTED")
    print("==============================\n")

    os.makedirs(CHART_PATH, exist_ok=True)

    # ================================
    # BASIC DATA INSPECTION
    # ================================
    print("🔍 Dataset Shape:", df.shape)
    print("\n🔍 Data Types:\n", df.dtypes)
    print("\n🔍 Missing Values:\n", df.isnull().sum())
    print("\n🔍 Statistical Summary:\n", df.describe())

    # ================================
    # 1️⃣ SURVIVAL COUNT
    # ================================
    plt.figure(figsize=(6,4))
    sns.countplot(x="Survived", data=df)
    plt.title("Survival Count")
    plt.savefig(CHART_PATH + "survival_count.png")
    plt.close()

    # ================================
    # 2️⃣ GENDER DISTRIBUTION
    # ================================
    plt.figure(figsize=(6,4))
    sns.countplot(x="Sex", data=df)
    plt.title("Gender Distribution (Encoded)")
    plt.savefig(CHART_PATH + "gender_distribution.png")
    plt.close()

    # ================================
    # 3️⃣ SURVIVAL BY GENDER
    # ================================
    plt.figure(figsize=(6,4))
    sns.barplot(x="Sex", y="Survived", data=df)
    plt.title("Survival Rate by Gender")
    plt.savefig(CHART_PATH + "survival_by_gender.png")
    plt.close()

    # ================================
    # 4️⃣ CLASS DISTRIBUTION
    # ================================
    plt.figure(figsize=(6,4))
    sns.countplot(x="Pclass", data=df)
    plt.title("Passenger Class Distribution")
    plt.savefig(CHART_PATH + "class_distribution.png")
    plt.close()

    # ================================
    # 5️⃣ SURVIVAL BY CLASS
    # ================================
    plt.figure(figsize=(6,4))
    sns.barplot(x="Pclass", y="Survived", data=df)
    plt.title("Survival Rate by Passenger Class")
    plt.savefig(CHART_PATH + "class_vs_survival.png")
    plt.close()

    # ================================
    # 6️⃣ AGE DISTRIBUTION
    # ================================
    plt.figure(figsize=(8,4))
    sns.histplot(df["Age"], kde=True, bins=30)
    plt.title("Age Distribution")
    plt.savefig(CHART_PATH + "age_distribution.png")
    plt.close()

    # ================================
    # 7️⃣ FARE DISTRIBUTION
    # ================================
    plt.figure(figsize=(8,4))
    sns.histplot(df["Fare"], kde=True, bins=40)
    plt.title("Fare Distribution")
    plt.savefig(CHART_PATH + "fare_distribution.png")
    plt.close()

    # ================================
    # 8️⃣ EMBARKED DISTRIBUTION
    # ================================
    plt.figure(figsize=(6,4))
    sns.countplot(x="Embarked", data=df)
    plt.title("Embarked Port Distribution (Encoded)")
    plt.savefig(CHART_PATH + "embarked_distribution.png")
    plt.close()

    # ================================
    # 🔟 CORRELATION HEATMAP (NUMERIC ONLY ✅ FIX)
    # ================================
    numeric_df = df.select_dtypes(include=[np.number])

    plt.figure(figsize=(12,7))
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True)
    plt.title("Feature Correlation Heatmap")
    plt.savefig(CHART_PATH + "correlation_heatmap.png")
    plt.close()

    # ================================
    # 1️⃣1️⃣ BOX PLOT (Fare Outliers)
    # ================================
    plt.figure(figsize=(8,4))
    sns.boxplot(x=df["Fare"])
    plt.title("Fare Outlier Detection")
    plt.savefig(CHART_PATH + "fare_outliers.png")
    plt.close()

    # ================================
    # ✅ INTERACTIVE PLOTLY CHARTS
    # ================================
    fig1 = px.bar(df, x="Pclass", y="Survived", color="Sex",
                  title="Interactive Survival by Passenger Class")
    fig1.write_html(CHART_PATH + "interactive_survival_by_class.html")

    fig2 = px.scatter(df, x="Age", y="Fare", color="Survived",
                      title="Interactive Age vs Fare Survival")
    fig2.write_html(CHART_PATH + "interactive_age_vs_fare.html")

    fig3 = px.bar(df, x="Embarked", y="Survived", color="Sex",
                  title="Interactive Survival by Embarked Port")
    fig3.write_html(CHART_PATH + "interactive_embarked_survival.html")

    print("\n✅ ALL EDA CHARTS CREATED SUCCESSFULLY!")
    print("📁 Check folder: outputs/charts/")
    print("==============================\n")


# ✅ ✅ ✅ AUTO EXECUTION BLOCK
if __name__ == "__main__":

    print("🔄 Loading Cleaned Dataset...")

    if not os.path.exists(DATA_PATH):
        print("❌ Cleaned data not found!")
        print("👉 Pehle main.py run karo:")
        print("python main.py")
    else:
        df = pd.read_csv(DATA_PATH)
        perform_eda(df)
    print("✅ EDA Process Completed.")