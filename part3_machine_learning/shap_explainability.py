"""
shap_explainability.py

Part 3 - Explainable AI

Goal:
Explain Random Forest Classification Model

Outputs:

figures/
    shap_summary_bar.png
    shap_summary_beeswarm.png
"""

import pandas as pd
import numpy as np

from pathlib import Path

import shap
import joblib

import matplotlib.pyplot as plt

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

MODEL_FILE = (
    BASE_DIR
    / "models"
    / "random_forest_classifier.pkl"
)

FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(INPUT_FILE)

# =====================================================
# TARGET REMOVAL
# =====================================================

drop_cols = [

    "high_risk",

    "traffic_volume",

    "traffic_volume_scaled",

    "traffic_category",

    "date_time",

    "holiday",

    "weather_main",

    "weather_description",

    "temp_scaled"
]

X = df.drop(columns=drop_cols)

# =====================================================
# LOAD MODEL
# =====================================================

model = joblib.load(MODEL_FILE)

# =====================================================
# SAMPLE DATA
# =====================================================

sample_size = 1000

X_sample = X.sample(
    sample_size,
    random_state=42
)

# =====================================================
# SHAP EXPLAINER
# =====================================================

explainer = shap.TreeExplainer(
    model
)

shap_values = explainer.shap_values(
    X_sample
)

# =====================================================
# BINARY CLASSIFICATION FIX
# =====================================================

if isinstance(shap_values, list):
    shap_values = shap_values[1]

# =====================================================
# SUMMARY BAR
# =====================================================

shap.summary_plot(

    shap_values,

    X_sample,

    plot_type="bar",

    show=False
)

plt.savefig(
    FIGURES_DIR /
    "shap_summary_bar.png",
    bbox_inches="tight"
)

plt.close()

# =====================================================
# SUMMARY BEESWARM
# =====================================================

shap.summary_plot(

    shap_values,

    X_sample,

    show=False
)

plt.savefig(
    FIGURES_DIR /
    "shap_summary_beeswarm.png",
    bbox_inches="tight"
)

plt.close()

print(
    "\nSHAP analysis complete."
)