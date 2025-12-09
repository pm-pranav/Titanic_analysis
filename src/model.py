import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import os

DATA_PATH = "data/processed/titanic_final_100k.csv"
MODEL_PATH = "model.pkl"
REPORT_PATH = "outputs/reports/model_report.txt"
CHART_PATH = "outputs/charts/feature_importance.png"


def train_model(df):

    print("Model Training Started...")

    os.makedirs("outputs/reports", exist_ok=True)
    os.makedirs("outputs/charts", exist_ok=True)

    X = df[
        ["Pclass", "Sex", "Age", "Fare", "FamilySize", "FarePerPerson", "AgeGroup"]
    ]

    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    joblib.dump(model, MODEL_PATH)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("Model Accuracy:\n")
        f.write(str(accuracy))
        f.write("\n\nClassification Report:\n")
        f.write(report)
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(matrix))

    importances = model.feature_importances_

    plt.figure()
    plt.bar(X.columns, importances)
    plt.xticks(rotation=45)
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig(CHART_PATH)
    plt.close()

    print("Model Trained Successfully")
    print("Accuracy:", accuracy)
    print("Model saved as model.pkl")
    print("Report saved at:", REPORT_PATH)
    print("Chart saved at:", CHART_PATH)


if __name__ == "__main__":

    print("Loading Feature Engineered Dataset for Model Training...")

    if not os.path.exists(DATA_PATH):
        print("Feature engineered dataset not found!")
        print("Please run this first: python src/feature_engineering.py")
    else:
        df = pd.read_csv(DATA_PATH)
        train_model(df)
        print("✅ Model Training Process Completed.")