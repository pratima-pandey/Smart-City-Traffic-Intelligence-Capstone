"""
association_rules.py

Part 3 - Association Rule Mining

Goal:
Discover relationships between
traffic, weather and time patterns.

Outputs:

evaluation/
    association_rules.csv

"""

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from mlxtend.frequent_patterns import (
    apriori,
    association_rules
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

EVALUATION_DIR = BASE_DIR / "evaluation"
EVALUATION_DIR.mkdir(exist_ok=True)

FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(INPUT_FILE)

# =====================================================
# CREATE CATEGORICAL BINS
# =====================================================

# Hour Categories

df["hour_category"] = pd.cut(

    df["hour"],

    bins=[-1, 5, 11, 17, 23],

    labels=[
        "Night",
        "Morning",
        "Afternoon",
        "Evening"
    ]
)

# Temperature Categories

df["temp_category"] = pd.qcut(

    df["temp"],

    q=3,

    labels=[
        "LowTemp",
        "MediumTemp",
        "HighTemp"
    ]
)

# Traffic Categories

df["traffic_category_apriori"] = pd.qcut(

    df["traffic_volume"],

    q=3,

    labels=[
        "LowTraffic",
        "MediumTraffic",
        "HighTraffic"
    ]
)

# =====================================================
# CREATE TRANSACTION DATA
# =====================================================

basket = pd.DataFrame()

basket["hour"] = (
    "Hour_" +
    df["hour_category"].astype(str)
)

basket["temp"] = (
    "Temp_" +
    df["temp_category"].astype(str)
)

basket["traffic"] = (
    "Traffic_" +
    df["traffic_category_apriori"].astype(str)
)

basket["weather"] = (
    "Weather_" +
    df["weather_main"].astype(str)
)

# =====================================================
# ONE HOT ENCODE
# =====================================================

transactions = pd.get_dummies(
    basket.stack()
).groupby(level=0).sum()

transactions = transactions.astype(bool)

# =====================================================
# APRIORI
# =====================================================

frequent_itemsets = apriori(

    transactions,

    min_support=0.05,

    use_colnames=True
)

# =====================================================
# ASSOCIATION RULES
# =====================================================

rules = association_rules(

    frequent_itemsets,

    metric="confidence",

    min_threshold=0.50
)

# =====================================================
# CLEAN OUTPUT
# =====================================================

rules = rules[[
    "antecedents",
    "consequents",
    "support",
    "confidence",
    "lift"
]]

rules["antecedents"] = (

    rules["antecedents"]

    .astype(str)
)

rules["consequents"] = (

    rules["consequents"]

    .astype(str)
)

rules = (

    rules.sort_values(

        by="lift",

        ascending=False
    )

)

# =====================================================
# SAVE OUTPUT
# =====================================================

rules.to_csv(

    EVALUATION_DIR

    / "association_rules.csv",

    index=False
)

print(
    "\nTop Association Rules\n"
)

print(
    rules.head(10)
)

# =====================================================
# TOP RULE VISUALIZATION
# =====================================================

# top_rules = rules.head(10)

# plt.figure(figsize=(10, 6))

# sns.barplot(
#     data=top_rules,
#     x="lift",
#     y="antecedents",
#     hue="consequents"
# )

# plt.title("Top Association Rules")

# plt.tight_layout()

# plt.savefig(
#     FIGURES_DIR /
#     "top_association_rules.png"
# )

# plt.close()

print(
    "\nAssociation Rule Mining Complete."
)