"""
regression.py

Part 3 - Supervised Learning
Regression Model

Goal:
Predict traffic volume
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================================
# PATHS
# =====================================================

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

INPUT_FILE = (
    BASE_DIR.parent
    / "part2_python"
    / "traffic_featured.csv"
)

if not INPUT_FILE.exists():
    INPUT_FILE = BASE_DIR / "traffic_featured.csv"

MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

EVALUATION_DIR = BASE_DIR / "evaluation"
EVALUATION_DIR.mkdir(exist_ok=True)

FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(INPUT_FILE)

# =====================================================
# TARGET
# =====================================================

y = df["traffic_volume"]

# =====================================================
# REMOVE LEAKAGE COLUMNS
# =====================================================

drop_cols = [
    "traffic_volume",
    "traffic_volume_scaled",
    "high_risk",
    "traffic_category",
    "date_time",
    "holiday",
    "weather_main",
    "weather_description"
]

X = df.drop(columns=drop_cols)

# =====================================================
# SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# =====================================================
# LINEAR REGRESSION
# =====================================================

lr_model = LinearRegression()

lr_model.fit(
    X_train,
    y_train
)

lr_pred = lr_model.predict(X_test)

# =====================================================
# RANDOM FOREST REGRESSOR
# =====================================================

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(
    X_train,
    y_train
)

rf_pred = rf_model.predict(X_test)

# =====================================================
# EVALUATION
# =====================================================

def evaluate_model(
    model_name,
    y_true,
    predictions
):

    mae = mean_absolute_error(
        y_true,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            predictions
        )
    )

    r2 = r2_score(
        y_true,
        predictions
    )

    return {
        "Model": model_name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4)
    }

results = [

    evaluate_model(
        "Linear Regression",
        y_test,
        lr_pred
    ),

    evaluate_model(
        "Random Forest",
        y_test,
        rf_pred
    )
]

metrics_df = pd.DataFrame(results)

metrics_df.to_csv(
    EVALUATION_DIR /
    "regression_metrics.csv",
    index=False
)

print(metrics_df)

# =====================================================
# SAVE MODELS
# =====================================================

joblib.dump(
    lr_model,
    MODELS_DIR /
    "linear_regression.pkl"
)

joblib.dump(
    rf_model,
    MODELS_DIR /
    "random_forest_regressor.pkl"
)

# =====================================================
# ACTUAL VS PREDICTED
# =====================================================

sample_size = min(
    1000,
    len(y_test)
)

actual_sample = y_test.iloc[:sample_size]

pred_sample = rf_pred[:sample_size]

plt.figure(figsize=(8, 6))

plt.scatter(
    actual_sample,
    pred_sample,
    alpha=0.5
)

plt.plot(
    [
        actual_sample.min(),
        actual_sample.max()
    ],
    [
        actual_sample.min(),
        actual_sample.max()
    ],
    color="red"
)

plt.xlabel("Actual Traffic")

plt.ylabel("Predicted Traffic")

plt.title(
    "Actual vs Predicted Traffic Volume"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR /
    "regression_actual_vs_predicted.png"
)

plt.close()

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

importance_df = pd.DataFrame({

    "Feature": X.columns,

    "Importance":
        rf_model.feature_importances_

}).sort_values(
    by="Importance",
    ascending=False
)

top_features = importance_df.head(15)

plt.figure(
    figsize=(10, 6)
)

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title(
    "Regression Feature Importance"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR /
    "regression_feature_importance.png"
)

plt.close()

print("\nRegression complete.")