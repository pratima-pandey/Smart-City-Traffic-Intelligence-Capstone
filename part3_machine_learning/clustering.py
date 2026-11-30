"""
clustering.py

Part 3 - Unsupervised Learning

Goal:
Traffic Pattern Segmentation using K-Means Clustering

Outputs:

evaluation/
    cluster_summary.csv

figures/
    elbow_curve.png
    traffic_clusters.png
"""

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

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
# FEATURES FOR CLUSTERING
# =====================================================

cluster_features = [

    "hour",

    "temp",

    "traffic_volume",

    "clouds_all"
]

X = df[cluster_features]

# =====================================================
# SCALING
# =====================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =====================================================
# ELBOW METHOD
# =====================================================

inertia = []

k_values = range(2, 11)

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    inertia.append(
        model.inertia_
    )

plt.figure(figsize=(8, 5))

plt.plot(
    k_values,
    inertia,
    marker="o"
)

plt.title(
    "Elbow Method"
)

plt.xlabel(
    "Number of Clusters"
)

plt.ylabel(
    "Inertia"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR /
    "elbow_curve.png"
)

plt.close()

# =====================================================
# FINAL MODEL
# =====================================================

K = 3

kmeans = KMeans(

    n_clusters=K,

    random_state=42,

    n_init=10
)

clusters = kmeans.fit_predict(
    X_scaled
)

df["cluster"] = clusters

# =====================================================
# CLUSTER SUMMARY
# =====================================================

cluster_summary = (

    df.groupby("cluster")

    .agg({

        "traffic_volume": "mean",

        "temp": "mean",

        "hour": "mean"

    })

    .rename(
        columns={

            "traffic_volume":
                "avg_traffic",

            "temp":
                "avg_temp",

            "hour":
                "avg_hour"
        }
    )

)

cluster_summary["size"] = (

    df.groupby("cluster")

    .size()

)

cluster_summary = (

    cluster_summary

    .round(2)

)

cluster_summary.to_csv(

    EVALUATION_DIR

    / "cluster_summary.csv"

)

print(
    "\nCluster Summary\n"
)

print(
    cluster_summary
)

# =====================================================
# PCA VISUALIZATION
# =====================================================

pca = PCA(
    n_components=2
)

pca_data = pca.fit_transform(
    X_scaled
)

plot_df = pd.DataFrame({

    "PC1":
        pca_data[:, 0],

    "PC2":
        pca_data[:, 1],

    "cluster":
        clusters
})

plt.figure(
    figsize=(10, 7)
)

sns.scatterplot(

    data=plot_df,

    x="PC1",

    y="PC2",

    hue="cluster",

    palette="Set1",

    alpha=0.7
)

plt.title(
    "Traffic Clusters"
)

plt.tight_layout()

plt.savefig(

    FIGURES_DIR

    / "traffic_clusters.png"
)

plt.close()

print(
    "\nClustering complete."
)