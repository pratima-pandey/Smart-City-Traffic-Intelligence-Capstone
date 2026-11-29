"""
feature_engineering.py

Smart City Traffic Intelligence
Part 2 - Feature Engineering

Input:
    traffic_cleaned.csv

Output:
    traffic_featured.csv
"""

import pandas as pd
import numpy as np
import logging

from sklearn.preprocessing import MinMaxScaler
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "traffic_cleaned.csv"

OUTPUT_FILE = BASE_DIR / "traffic_featured.csv"

LOG_FILE = BASE_DIR / "pipeline.log"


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
        f"Feature engineering input loaded. Shape={df.shape}"
    )

    return df


# =====================================================
# TIME FEATURES
# =====================================================

def create_time_features(df):

    df["date_time"] = pd.to_datetime(df["date_time"])

    df["hour"] = df["date_time"].dt.hour

    df["day_of_week"] = df["date_time"].dt.dayofweek

    df["month"] = df["date_time"].dt.month

    df["year"] = df["date_time"].dt.year

    df["is_weekend"] = np.where(
        df["day_of_week"].isin([5, 6]),
        1,
        0
    )

    return df


# =====================================================
# CYCLICAL FEATURES
# =====================================================

def create_cyclical_features(df):

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    df["dow_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["dow_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    return df


# =====================================================
# HOLIDAY FEATURE
# =====================================================

def create_holiday_feature(df):

    df["is_holiday"] = np.where(
        df["holiday"] == "No Holiday",
        0,
        1
    )

    return df


# =====================================================
# VISIBILITY FEATURE
# =====================================================

def create_visibility_feature(df):

    low_visibility_conditions = [
        "Fog",
        "Mist",
        "Haze",
        "Smoke",
        "Squall"
    ]

    df["is_low_visibility"] = np.where(
        df["weather_main"].isin(
            low_visibility_conditions
        ),
        1,
        0
    )

    return df


# =====================================================
# CONGESTION CATEGORY
# =====================================================

def create_congestion_category(df):

    conditions = [
        df["traffic_volume"] < 4500,

        (
            (df["traffic_volume"] >= 4500)
            &
            (df["traffic_volume"] <= 5500)
        ),

        df["traffic_volume"] > 5500
    ]

    choices = [
        "Low",
        "Medium",
        "High"
    ]

    df["traffic_category"] = np.select(
        conditions,
        choices,
        default="Low"
    )

    return df


# =====================================================
# HIGH RISK TARGET
# =====================================================

def create_high_risk_target(df):

    df["high_risk"] = np.where(
        df["traffic_volume"] > 5500,
        1,
        0
    )

    return df


# =====================================================
# NORMALIZATION
# =====================================================

def normalize_features(df):

    scaler = MinMaxScaler()

    df["temp_scaled"] = scaler.fit_transform(
        df[["temp"]]
    )

    df["traffic_volume_scaled"] = scaler.fit_transform(
        df[["traffic_volume"]]
    )

    return df


# =====================================================
# WEATHER ONE HOT ENCODING
# =====================================================

def encode_weather(df):

    weather_encoded = pd.get_dummies(
        df["weather_main"],
        prefix="weather",
        dtype=int
    )

    df = pd.concat(
        [df, weather_encoded],
        axis=1
    )

    return df


# =====================================================
# SAVE DATA
# =====================================================

def save_output(df, logger):

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    logger.info(
        f"Featured dataset saved. Shape={df.shape}"
    )


# =====================================================
# MAIN
# =====================================================

def main():

    logger = setup_logging()

    df = load_data(logger)

    df = create_time_features(df)

    df = create_cyclical_features(df)

    df = create_holiday_feature(df)

    df = create_visibility_feature(df)

    df = create_congestion_category(df)

    df = create_high_risk_target(df)

    df = normalize_features(df)

    df = encode_weather(df)

    save_output(df, logger)

    logger.info(
        "Feature engineering completed successfully."
    )


if __name__ == "__main__":
    main()