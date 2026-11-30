"""
classification.py

Part 3 - Supervised Learning
Classification Model

Goal:
Predict high-risk congestion.

Target:
high_risk
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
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

y = df["high_risk"]

# =====================================================
# REMOVE LEAKAGE COLUMNS
# =====================================================

drop_cols = [
    "high_risk",
    "traffic_volume",
    "traffic_volume_scaled",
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
    random_state=42,
    stratify=y
)

# =====================================================
# LOGISTIC REGRESSION
# =====================================================

log_model = LogisticRegression(
    solver="liblinear",
    class_weight="balanced",
    random_state=42
)

log_model.fit(
    X_train,
    y_train
)

log_pred = log_model.predict(X_test)

log_prob = log_model.predict_proba(X_test)[:, 1]

# =====================================================
# RANDOM FOREST
# =====================================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(
    X_train,
    y_train
)

rf_pred = rf_model.predict(X_test)

rf_prob = rf_model.predict_proba(X_test)[:, 1]

# =====================================================
# EVALUATION FUNCTION
# =====================================================

def evaluate_model(
    model_name,
    y_true,
    y_pred,
    y_prob
):

    return {
        "Model": model_name,
        "Accuracy":
            round(
                accuracy_score(
                    y_true,
                    y_pred
                ),
                4
            ),

        "Precision":
            round(
                precision_score(
                    y_true,
                    y_pred
                ),
                4
            ),

        "Recall":
            round(
                recall_score(
                    y_true,
                    y_pred
                ),
                4
            ),

        "F1 Score":
            round(
                f1_score(
                    y_true,
                    y_pred
                ),
                4
            ),

        "ROC AUC":
            round(
                roc_auc_score(
                    y_true,
                    y_prob
                ),
                4
            )
    }

# =====================================================
# METRICS
# =====================================================

results = [

    evaluate_model(
        "Logistic Regression",
        y_test,
        log_pred,
        log_prob
    ),

    evaluate_model(
        "Random Forest",
        y_test,
        rf_pred,
        rf_prob
    )

]

metrics_df = pd.DataFrame(results)

metrics_df.to_csv(
    EVALUATION_DIR /
    "classification_metrics.csv",
    index=False
)

print(metrics_df)

# =====================================================
# SAVE MODELS
# =====================================================

joblib.dump(
    log_model,
    MODELS_DIR /
    "logistic_regression.pkl"
)

joblib.dump(
    rf_model,
    MODELS_DIR /
    "random_forest_classifier.pkl"
)

# =====================================================
# CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    y_test,
    rf_pred
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title(
    "Random Forest Confusion Matrix"
)

plt.ylabel("Actual")

plt.xlabel("Predicted")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR /
    "confusion_matrix.png"
)

plt.close()

# =====================================================
# ROC CURVE
# =====================================================

fpr, tpr, _ = roc_curve(
    y_test,
    rf_prob
)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label="Random Forest"
)

plt.plot(
    [0, 1],
    [0, 1],
    "--"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "ROC Curve"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    FIGURES_DIR /
    "roc_curve.png"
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
    "Top Feature Importances"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR /
    "feature_importance.png"
)

plt.close()

print("\nClassification complete.")