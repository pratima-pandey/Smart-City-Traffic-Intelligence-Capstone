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
