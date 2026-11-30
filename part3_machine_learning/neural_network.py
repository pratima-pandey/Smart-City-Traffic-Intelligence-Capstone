"""
neural_network.py

Part 3 - Deep Learning

Goal:
Predict high-risk congestion
using a Neural Network

Outputs:

models/
    traffic_nn.keras

evaluation/
    neural_network_metrics.csv

figures/
    neural_network_accuracy.png
    neural_network_loss.png
"""

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import tensorflow as tf

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping
)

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

    "weather_description",

    "temp_scaled"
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
# MODEL
# =====================================================

model = Sequential([

    Dense(
        64,
        activation="relu",
        input_shape=(X_train.shape[1],)
    ),

    Dropout(0.20),

    Dense(
        32,
        activation="relu"
    ),

    Dropout(0.20),

    Dense(
        1,
        activation="sigmoid"
    )
])

# =====================================================
# COMPILE
# =====================================================

model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=["accuracy"]
)

# =====================================================
# EARLY STOPPING
# =====================================================

early_stop = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True
)

# =====================================================
# TRAIN
# =====================================================

from sklearn.utils.class_weight import compute_class_weight

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    0: weights[0],
    1: weights[1]
}

history = model.fit(
    X_train,
    y_train,
    validation_split=0.20,
    epochs=30,
    batch_size=32,
    callbacks=[early_stop],
    class_weight=class_weights,
    verbose=1
)

# =====================================================
# PREDICTIONS
# =====================================================

probabilities = model.predict(X_test)

predictions = (

    probabilities > 0.50

).astype(int)

# =====================================================
# METRICS
# =====================================================

accuracy = accuracy_score(

    y_test,
    predictions
)

precision = precision_score(

    y_test,
    predictions
)

recall = recall_score(

    y_test,
    predictions
)

f1 = f1_score(

    y_test,
    predictions
)

metrics_df = pd.DataFrame({

    "Metric": [

        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],

    "Value": [

        accuracy,

        precision,

        recall,

        f1
    ]
})

metrics_df.to_csv(

    EVALUATION_DIR /
    "neural_network_metrics.csv",

    index=False
)

print(
    metrics_df
)

# =====================================================
# SAVE MODEL
# =====================================================

model.save(

    MODELS_DIR /
    "traffic_nn.keras"
)

# =====================================================
# ACCURACY CURVE
# =====================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history.history["accuracy"],
    label="Train"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation"
)

plt.title(
    "Neural Network Accuracy"
)

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.tight_layout()

plt.savefig(

    FIGURES_DIR /
    "neural_network_accuracy.png"
)

plt.close()

# =====================================================
# LOSS CURVE
# =====================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history.history["loss"],
    label="Train"
)

plt.plot(
    history.history["val_loss"],
    label="Validation"
)

plt.title(
    "Neural Network Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.tight_layout()

plt.savefig(

    FIGURES_DIR /
    "neural_network_loss.png"
)

plt.close()

print(
    "\nNeural Network Training Complete."
)