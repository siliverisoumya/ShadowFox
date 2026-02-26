# loan_approval_dashboard.py

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

# ----------------------------------------------------------
# THEME SYSTEM
# ----------------------------------------------------------

def set_theme(theme="dark"):

    themes = {
        "dark": {"style": "dark_background", "palette": "magma"},
        "light": {"style": "default", "palette": "coolwarm"},
        "neon": {"style": "dark_background", "palette": "viridis"},
        "pastel": {"style": "whitegrid", "palette": "pastel"}
    }

    chosen = themes.get(theme, themes["dark"])

    plt.style.use(chosen["style"])
    sns.set_palette(chosen["palette"])


# ----------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------

def load_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "loan_prediction.csv")
    print("Loading:", csv_path)
    return pd.read_csv(csv_path)


# ----------------------------------------------------------
# FEATURE ENGINEERING
# ----------------------------------------------------------

def engineer_features(df):

    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["Income_Loan_Ratio"] = df["TotalIncome"] / (df["LoanAmount"] + 1)
    df["Financial_Health_Index"] = df["TotalIncome"] - (df["LoanAmount"] * 10)

    return df


# ----------------------------------------------------------
# VISUAL ANALYSIS
# ----------------------------------------------------------

def correlation_heatmap(df):
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), annot=False)
    plt.title("Feature Correlation Heatmap")
    plt.show()


def approval_by_category(df, column):
    plt.figure(figsize=(6, 4))
    sns.countplot(x=column, hue="Loan_Status", data=df)
    plt.title(f"Loan Approval by {column}")
    plt.show()


# ----------------------------------------------------------
# PREPROCESSING
# ----------------------------------------------------------

def preprocess(df):

    df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

    X = df.drop(["Loan_Status", "Loan_ID"], axis=1)
    y = df["Loan_Status"]

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
    categorical_features = X.select_dtypes(include=["object"]).columns

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    return X, y, preprocessor


# ----------------------------------------------------------
# TRAIN MODEL
# ----------------------------------------------------------

def train_model(X_train, y_train, preprocessor):

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            random_state=42
        ))
    ])

    scores = cross_val_score(model, X_train, y_train,
                             cv=5, scoring="f1")

    print("Cross-Validation F1 Score:", np.mean(scores))

    model.fit(X_train, y_train)
    return model


# ----------------------------------------------------------
# ADVANCED EVALUATION
# ----------------------------------------------------------

def evaluate(model, X_test, y_test, threshold=0.6):

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    print("\nThreshold:", threshold)
    print(classification_report(y_test, predictions))

    auc = roc_auc_score(y_test, probabilities)
    print("ROC-AUC Score:", auc)

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Confusion Matrix")
    plt.show()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr)
    plt.plot([0,1], [0,1])
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.show()

    # Risk Score Distribution
    risk_scores = (1 - probabilities) * 100
    plt.figure(figsize=(6,4))
    sns.histplot(risk_scores, kde=True)
    plt.title("Risk Score Distribution")
    plt.show()

    # Threshold Impact Graph
    thresholds = np.arange(0.1, 0.9, 0.05)
    approvals = []

    for t in thresholds:
        preds = (probabilities >= t).astype(int)
        approvals.append(sum(preds))

    plt.figure(figsize=(6,4))
    plt.plot(thresholds, approvals)
    plt.title("Approval Count vs Threshold")
    plt.xlabel("Threshold")
    plt.ylabel("Approved Loans")
    plt.show()

    # Business Cost
    fp = cm[0][1]
    fn = cm[1][0]
    cost = (fp * 50000) + (fn * 10000)
    print("Estimated Business Cost:", cost)


# ----------------------------------------------------------
# FEATURE IMPORTANCE
# ----------------------------------------------------------

def feature_importance(model):

    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):

        feature_names = model.named_steps["preprocessing"].get_feature_names_out()
        importances = classifier.feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)

        plt.figure(figsize=(8,6))
        sns.barplot(
            x=importance_df["Importance"].head(10),
            y=importance_df["Feature"].head(10)
        )
        plt.title("Top 10 Important Features")
        plt.show()


# ----------------------------------------------------------
# FAIRNESS CHECK
# ----------------------------------------------------------

def fairness_check(df):
    print("\nApproval Rate by Gender:")
    print(pd.crosstab(df["Gender"], df["Loan_Status"], normalize="index"))


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------

def main():

    set_theme("neon")   # change theme here

    df = load_data()

    df = engineer_features(df)

    correlation_heatmap(df)

    approval_by_category(df, "Education")
    approval_by_category(df, "Property_Area")

    fairness_check(df)

    X, y, preprocessor = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = train_model(X_train, y_train, preprocessor)

    evaluate(model, X_test, y_test, threshold=0.6)

    feature_importance(model)


if __name__ == "__main__":
    main()