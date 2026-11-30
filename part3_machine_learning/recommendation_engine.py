"""
recommendation_engine.py

Traffic Recommendation System

Uses:
1. RandomForestClassifier
2. RandomForestRegressor

Outputs:
Travel recommendations
"""

import pandas as pd
import joblib

from pathlib import Path

# =====================================================
# PATHS
# =====================================================

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

CLASSIFIER_PATH = (
    BASE_DIR /
    "models" /
    "random_forest_classifier.pkl"
)

REGRESSOR_PATH = (
    BASE_DIR /
    "models" /
    "random_forest_regressor.pkl"
)

# =====================================================
# LOAD MODELS
# =====================================================

clf = joblib.load(CLASSIFIER_PATH)

reg = joblib.load(REGRESSOR_PATH)

# =====================================================
# FEATURES
# =====================================================

df = pd.read_csv("traffic_featured.csv")

# Build X exactly as used during training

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

# Use one record as sample

sample = X.iloc[[100]]

# =====================================================
# PREDICTIONS
# =====================================================

risk = clf.predict(sample)[0]

volume = reg.predict(sample)[0]

# =====================================================
# RECOMMENDATION LOGIC
# =====================================================

if risk == 1:

    recommendation = (
        "High congestion risk. "
        "Consider delaying travel."
    )

elif volume > 4000:

    recommendation = (
        "Moderate traffic expected."
    )

else:

    recommendation = (
        "Good travel window."
    )

# =====================================================
# OUTPUT
# =====================================================

print("\nPredicted Traffic Volume:")

print(round(volume))

print("\nHigh Risk:")

print(risk)

print("\nRecommendation:")

print(recommendation)