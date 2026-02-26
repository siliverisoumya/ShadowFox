# advanced_boston_house_price_prediction.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


# ----------------------------------------------------------
# THEME SYSTEM (FIXED VERSION)
# ----------------------------------------------------------

def set_theme(theme="dark"):

    themes = {
        "dark": {"mpl": "dark_background", "sns": "dark"},
        "light": {"mpl": "default", "sns": "white"},
        "neon": {"mpl": "dark_background", "sns": "dark"},
        "pastel": {"mpl": "default", "sns": "whitegrid"}
    }

    chosen = themes.get(theme, themes["dark"])

    plt.style.use(chosen["mpl"])
    sns.set_style(chosen["sns"])
    sns.set_palette("viridis")


# ----------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------

def load_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "HousingData.csv")
    print("Loading:", csv_path)
    return pd.read_csv(csv_path)


# ----------------------------------------------------------
# VISUAL ANALYSIS
# ----------------------------------------------------------

def correlation_heatmap(df):
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), annot=False)
    plt.title("Feature Correlation Heatmap")
    plt.show()


def price_distribution(df):
    plt.figure(figsize=(6, 4))
    sns.histplot(df["MEDV"], kde=True)
    plt.title("House Price Distribution")
    plt.xlabel("Median House Price")
    plt.show()


# ----------------------------------------------------------
# PREPROCESSING
# ----------------------------------------------------------

def preprocess(df):

    df.fillna(df.mean(numeric_only=True), inplace=True)

    X = df.drop("MEDV", axis=1)
    y = df["MEDV"]

    return X, y


# ----------------------------------------------------------
# MODEL TRAINING & COMPARISON
# ----------------------------------------------------------

def train_models(X_train, y_train):

    models = {
        "Linear": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=42)
    }

    trained = {}

    print("\nModel Comparison (Cross-Validation R2):")

    for name, model in models.items():

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        scores = cross_val_score(pipeline, X_train, y_train,
                                 cv=5, scoring="r2")

        print(f"{name}: {np.mean(scores):.4f}")

        pipeline.fit(X_train, y_train)
        trained[name] = pipeline

    return trained


# ----------------------------------------------------------
# EVALUATION
# ----------------------------------------------------------

def evaluate(model, X_test, y_test):

    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\nEvaluation Metrics:")
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 3))

    # Actual vs Predicted
    plt.figure(figsize=(6,5))
    sns.scatterplot(x=y_test, y=y_pred)
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()])
    plt.title("Actual vs Predicted Prices")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.show()

    # Residual Distribution
    residuals = y_test - y_pred
    plt.figure(figsize=(6,4))
    sns.histplot(residuals, kde=True)
    plt.title("Residual Distribution")
    plt.show()

    return y_pred


# ----------------------------------------------------------
# FEATURE IMPORTANCE (Random Forest)
# ----------------------------------------------------------

def feature_importance(model, X):

    reg = model.named_steps["model"]

    if hasattr(reg, "feature_importances_"):

        importance_df = pd.DataFrame({
            "Feature": X.columns,
            "Importance": reg.feature_importances_
        }).sort_values(by="Importance", ascending=False)

        plt.figure(figsize=(8,6))
        sns.barplot(
            x=importance_df["Importance"].head(10),
            y=importance_df["Feature"].head(10)
        )
        plt.title("Top 10 Important Features")
        plt.show()


# ----------------------------------------------------------
# LEARNING CURVE
# ----------------------------------------------------------

def plot_learning_curve(model, X, y):

    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=5, scoring="r2"
    )

    train_mean = train_scores.mean(axis=1)
    test_mean = test_scores.mean(axis=1)

    plt.figure(figsize=(6,4))
    plt.plot(train_sizes, train_mean)
    plt.plot(train_sizes, test_mean)
    plt.title("Learning Curve")
    plt.xlabel("Training Size")
    plt.ylabel("R2 Score")
    plt.legend(["Training Score", "Validation Score"])
    plt.show()


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------

def main():

    set_theme("pastel")   # Options: dark, light, neon, pastel

    df = load_data()

    correlation_heatmap(df)
    price_distribution(df)

    X, y = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    trained_models = train_models(X_train, y_train)

    best_model = trained_models["RandomForest"]

    evaluate(best_model, X_test, y_test)

    feature_importance(best_model, X)

    plot_learning_curve(best_model, X, y)


if __name__ == "__main__":
    main()