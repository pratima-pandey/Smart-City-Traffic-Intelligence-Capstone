"""
visualizations.py

Smart City Traffic Intelligence
Part 2 - Data Visualization

Input:
    traffic_featured.csv

Output:
    figures/
        traffic_by_hour.png
        weekday_vs_weekend.png
        temp_vs_traffic.png
        traffic_distribution.png
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import logging

from pathlib import Path

# =====================================================
# PATH CONFIGURATION
# =====================================================

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

INPUT_FILE = BASE_DIR / "traffic_featured.csv"

FIGURES_DIR = BASE_DIR / "figures"

LOG_FILE = BASE_DIR / "pipeline.log"

FIGURES_DIR.mkdir(exist_ok=True)

# =====================================================
# LOGGING
# =====================================================

def setup_logging():

    logger = logging.getLogger(__name__)

    logger.setLevel(logging.INFO)

    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler = logging.FileHandler(LOG_FILE)

    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    return logger


# =====================================================
# LOAD DATA
# =====================================================

def load_data(logger):

    df = pd.read_csv(INPUT_FILE)

    logger.info(
        f"Visualization dataset loaded. Shape={df.shape}"
    )

    return df


# =====================================================
# CHART 1
# TRAFFIC BY HOUR
# =====================================================

def traffic_by_hour(df, logger):

    plt.figure(figsize=(10, 6))

    hourly = (
        df.groupby("hour")["traffic_volume"]
        .mean()
        .reset_index()
    )

    sns.lineplot(
        data=hourly,
        x="hour",
        y="traffic_volume",
        marker="o"
    )

    plt.title("Average Traffic Volume by Hour")

    plt.xlabel("Hour of Day")

    plt.ylabel("Average Traffic Volume")

    plt.tight_layout()

    output_path = FIGURES_DIR / "traffic_by_hour.png"

    plt.savefig(output_path, dpi=300)

    plt.close()

    logger.info(
        f"Saved: {output_path.name}"
    )


# =====================================================
# CHART 2
# WEEKDAY VS WEEKEND
# =====================================================

def weekday_vs_weekend(df, logger):

    plt.figure(figsize=(8, 6))

    summary = (
        df.groupby("is_weekend")["traffic_volume"]
        .mean()
        .reset_index()
    )

    summary["day_type"] = summary["is_weekend"].map(
        {
            0: "Weekday",
            1: "Weekend"
        }
    )

    sns.barplot(
        data=summary,
        x="day_type",
        y="traffic_volume"
    )

    plt.title(
        "Average Traffic Volume: Weekday vs Weekend"
    )

    plt.xlabel("Day Type")

    plt.ylabel("Average Traffic Volume")

    plt.tight_layout()

    output_path = FIGURES_DIR / "weekday_vs_weekend.png"

    plt.savefig(output_path, dpi=300)

    plt.close()

    logger.info(
        f"Saved: {output_path.name}"
    )


# =====================================================
# CHART 3
# TEMPERATURE VS TRAFFIC
# =====================================================

def temp_vs_traffic(df, logger):

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="temp",
        y="traffic_volume",
        alpha=0.3
    )

    plt.title(
        "Temperature vs Traffic Volume"
    )

    plt.xlabel("Temperature (Kelvin)")

    plt.ylabel("Traffic Volume")

    plt.tight_layout()

    output_path = FIGURES_DIR / "temp_vs_traffic.png"

    plt.savefig(output_path, dpi=300)

    plt.close()

    logger.info(
        f"Saved: {output_path.name}"
    )


# =====================================================
# CHART 4
# TRAFFIC DISTRIBUTION
# =====================================================

def traffic_distribution(df, logger):

    plt.figure(figsize=(10, 6))

    sns.histplot(
        df["traffic_volume"],
        bins=30,
        kde=True
    )

    plt.title(
        "Traffic Volume Distribution"
    )

    plt.xlabel("Traffic Volume")

    plt.ylabel("Frequency")

    plt.tight_layout()

    output_path = (
        FIGURES_DIR
        / "traffic_distribution.png"
    )

    plt.savefig(output_path, dpi=300)

    plt.close()

    logger.info(
        f"Saved: {output_path.name}"
    )


# =====================================================
# MAIN
# =====================================================

def main():

    logger = setup_logging()

    df = load_data(logger)

    traffic_by_hour(df, logger)

    weekday_vs_weekend(df, logger)

    temp_vs_traffic(df, logger)

    traffic_distribution(df, logger)

    logger.info(
        "Visualizations completed successfully."
    )


if __name__ == "__main__":
    main()