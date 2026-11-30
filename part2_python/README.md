# Part 2 – Python Traffic Analytics Pipeline

## Overview

This module implements a complete traffic analytics pipeline for the Smart City Traffic Intelligence Capstone project.

The pipeline performs:

- Data ingestion and validation
- Data cleaning and preprocessing
- Feature engineering
- Exploratory visualizations
- Traffic intelligence command-line application
- Logging and reproducibility support

The dataset used is:

`Metro_Interstate_Traffic_Volume.csv`

---

## Folder Structure

```text
part2_python/

├── pipeline.py
├── feature_engineering.py
├── visualizations.py

├── traffic_cleaned.csv
├── traffic_featured.csv

├── pipeline.log

├── figures/
│   ├── traffic_by_hour.png
│   ├── weekday_vs_weekend.png
│   ├── temp_vs_traffic.png
│   └── traffic_distribution.png

└── mini_app/
    └── traffic_cli.py
```

---

## Prerequisites

Required Python packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## Execution Order

### Step 1 – Data Pipeline

```bash
python pipeline.py
```

Output:

```text
traffic_cleaned.csv
pipeline.log
```

Functions:

- Schema validation
- Missing value handling
- Duplicate removal
- Temperature outlier treatment
- Rainfall outlier treatment
- Datetime validation

---

### Step 2 – Feature Engineering

```bash
python feature_engineering.py
```

Output:

```text
traffic_featured.csv
```

Engineered Features:

- hour
- day_of_week
- month
- year
- is_weekend
- is_holiday
- is_low_visibility
- congestion category
- high_risk target variable
- cyclical features
- weather one-hot encoding
- feature scaling

---

### Step 3 – Data Visualization

```bash
python visualizations.py
```

Generated Figures:

```text
traffic_by_hour.png
weekday_vs_weekend.png
temp_vs_traffic.png
traffic_distribution.png
```

---

### Step 4 – Traffic Intelligence CLI

Run from:

```text
mini_app/
```

Examples:

```bash
python traffic_cli.py weekday-vs-weekend

python traffic_cli.py recommend-travel-time

python traffic_cli.py weather-impact

python traffic_cli.py traffic-on-date 2017-05-10
```

---

## Key Insights

### Traffic Pattern

- Peak traffic occurs around 15:00–16:00.
- Lowest traffic occurs around 03:00.

### Weekday vs Weekend

- Weekday average traffic: ~3533 vehicles
- Weekend average traffic: ~2571 vehicles

### Weather Impact

Highest average traffic:

```text
Clouds
```

Lowest average traffic:

```text
Squall
```

### Feature Engineering

Generated 35 features for downstream machine learning tasks.

---

## Outputs Produced

### Data Files

- traffic_cleaned.csv
- traffic_featured.csv

### Figures

- traffic_by_hour.png
- weekday_vs_weekend.png
- temp_vs_traffic.png
- traffic_distribution.png

### Logs

- pipeline.log

---

## Author

Pratima Pandey

Smart City Traffic Intelligence Capstone