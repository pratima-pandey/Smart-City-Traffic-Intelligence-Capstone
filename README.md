# Smart City Traffic Intelligence System

## Project Overview

This project develops an end-to-end Traffic Intelligence System using machine learning, data analytics, clustering, association rule mining, deep learning, and API deployment techniques.

The objective is to analyze traffic patterns, predict congestion risk, forecast traffic volume, discover hidden traffic behavior patterns, and provide travel recommendations.

Dataset:

**Metro Interstate Traffic Volume Dataset**

The project integrates:

- Data Engineering
- Feature Engineering
- Supervised Learning
- Unsupervised Learning
- Association Rule Mining
- Deep Learning
- Explainable AI
- Recommendation Engine
- API Deployment

---

# Project Architecture

```text
Raw Traffic Dataset
        │
        ▼
Data Cleaning Pipeline
        │
        ▼
Feature Engineering
        │
        ▼
 ┌──────────────────────┐
 │ Supervised Learning  │
 └──────────────────────┘
        │
 ┌──────┴────────┐
 ▼               ▼
Classification   Regression

        ▼
Unsupervised Learning
(Clustering)

        ▼
Association Rule Mining

        ▼
Deep Learning

        ▼
Recommendation Engine

        ▼
FastAPI Deployment
```

---

# Folder Structure

```text
smart-city-traffic-intelligence/

│
├── part2_python/
│
│   ├── pipeline.py
│   ├── feature_engineering.py
│   ├── visualizations.py
│   ├── traffic_cleaned.csv
│   ├── traffic_featured.csv
│   └── pipeline.log
│
├── part3_machine_learning/
│
│   ├── classification.py
│   ├── regression.py
│   ├── clustering.py
│   ├── association_rules.py
│   ├── neural_network.py
│   ├── recommendation_engine.py
│
│   ├── models/
│   │
│   │   ├── logistic_regression.pkl
│   │   ├── random_forest_classifier.pkl
│   │   ├── linear_regression.pkl
│   │   └── random_forest_regressor.pkl
│
│   ├── evaluation/
│   │
│   │   ├── classification_metrics.csv
│   │   ├── regression_metrics.csv
│   │   ├── cluster_summary.csv
│   │   └── association_rules.csv
│
│   └── figures/
│
├── deployment/
│   └── app.py
│
└── README.md
```

---

# Technologies Used

## Programming

- Python
- SQL

## Data Analysis

- Pandas
- NumPy

## Visualization

- Matplotlib
- Seaborn

## Machine Learning

- Scikit-Learn

## Deep Learning

- TensorFlow
- Keras

## Association Rule Mining

- Mlxtend

## Deployment

- FastAPI
- Uvicorn

---

# Data Engineering

## Pipeline Features

The data pipeline performs:

- Schema validation
- Missing value treatment
- Duplicate removal
- Outlier handling
- Datetime validation
- Logging

Outputs:

```text
traffic_cleaned.csv
pipeline.log
```

---

# Feature Engineering

Generated features include:

- hour
- day_of_week
- month
- year
- is_weekend
- is_holiday
- is_low_visibility
- hour_sin
- hour_cos
- dow_sin
- dow_cos
- weather encoding features

Output:

```text
traffic_featured.csv
```

---

# Supervised Learning

## Classification

Target:

```python
high_risk
```

Definition:

```python
1 = traffic_volume > 5500
0 = otherwise
```

Models:

- Logistic Regression
- Random Forest Classifier

### Best Model

Random Forest Classifier

Performance:

```text
Accuracy   : 96.15%
Precision  : 86.25%
Recall     : 87.89%
F1 Score   : 87.06%
ROC AUC    : 98.82%
```

---

## Regression

Target:

```python
traffic_volume
```

Models:

- Linear Regression
- Random Forest Regressor

### Best Model

Random Forest Regressor

Performance:

```text
MAE  : 225.96

RMSE : 412.31

R²   : 95.75%
```

---

# Unsupervised Learning

## K-Means Clustering

Features:

```text
hour
temp
traffic_volume
clouds_all
```

Clusters discovered:

- Low-demand overnight traffic
- Moderate daytime traffic
- High-demand daytime traffic

Silhouette Score:

```text
0.3068
```

Output:

```text
cluster_summary.csv
```

---

# Association Rule Mining

Algorithm:

```text
Apriori
```

Strong Rules Discovered:

```text
Hour_Night
→ Traffic_LowTraffic
```

```text
Weather_Clear + Hour_Night
→ Traffic_LowTraffic
```

```text
Weather_Snow
→ Temp_LowTemp
```

Output:

```text
association_rules.csv
```

---

# Deep Learning

Model:

```text
Feedforward Neural Network
```

Framework:

```text
TensorFlow Keras
```

Architecture:

```text
Input Layer

Dense(64)

Dropout(0.20)

Dense(32)

Dropout(0.20)

Dense(1)
```

The Random Forest model outperformed the neural network and was selected as the production model.

---

# Explainability

Feature importance analysis demonstrated that:

```text
hour
hour_sin
hour_cos
day_of_week
is_weekend
```

are the strongest drivers of traffic patterns.

Key conclusion:

> Traffic

## Missing Model Artifact

The Random Forest Regressor model artifact
(random_forest_regressor.pkl) exceeds GitHub
file-size limits.

To regenerate:

python regression.py