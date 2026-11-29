"""
pipeline.py

Smart City Traffic Intelligence
Part 2 - Data Pipeline Construction

Purpose:
    Load, validate, clean and save traffic data.

Author:
    Pratima Pandey

Output:
    traffic_cleaned.csv
    pipeline.log
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "Metro_Interstate_Traffic_Volume.csv"
OUTPUT_FILE = BASE_DIR / "traffic_cleaned.csv"
LOG_FILE = BASE_DIR / "pipeline.log"

EXPECTED_COLUMNS = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume"
]


# =====================================================
# LOGGING
# =====================================================

def setup_logging():
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    file_handler = logging.FileHandler(LOG_FILE)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


# =====================================================
# LOAD DATA
# =====================================================

def load_data(file_path, logger):
    try:
        df = pd.read_csv(file_path)

        logger.info(
            f"Raw file loaded successfully. "
            f"Rows={df.shape[0]}, Columns={df.shape[1]}"
        )

        return df

    except FileNotFoundError:
        logger.error(
            f"Input file not found: {file_path}",
            exc_info=True
        )
        raise

    except pd.errors.ParserError:
        logger.error(
            "CSV parsing error occurred.",
            exc_info=True
        )
        raise


# =====================================================
# SCHEMA VALIDATION
# =====================================================

def validate_schema(df, logger):

    missing_columns = [
        col for col in EXPECTED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        logger.error(
            f"Missing columns detected: {missing_columns}"
        )
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    logger.info("Schema validation successful.")


# =====================================================
# CLEAN HOLIDAYS
# =====================================================

def clean_holiday(df, logger):

    missing_count = df["holiday"].isna().sum()

    df["holiday"] = df["holiday"].fillna("No Holiday")

    logger.warning(
        f"Holiday values imputed. "
        f"Affected rows={missing_count}"
    )

    return df


# =====================================================
# WEATHER STANDARDIZATION
# =====================================================

def standardize_weather(df, logger):

    df["weather_description"] = (
        df["weather_description"]
        .str.strip()
        .str.lower()
    )

    logger.info(
        "Weather descriptions standardized."
    )

    return df


# =====================================================
# REMOVE DUPLICATES
# =====================================================

def remove_duplicates(df, logger):

    duplicate_count = df.duplicated().sum()

    df = df.drop_duplicates()

    logger.warning(
        f"Duplicate rows removed. "
        f"Affected rows={duplicate_count}"
    )

    return df


# =====================================================
# DATE VALIDATION
# =====================================================

def validate_datetime(df, logger):

    df["date_time"] = pd.to_datetime(
        df["date_time"],
        errors="coerce"
    )

    invalid_dates = df["date_time"].isna().sum()

    if invalid_dates > 0:

        logger.warning(
            f"Invalid dates detected. "
            f"Affected rows={invalid_dates}"
        )

        df = df.dropna(subset=["date_time"])

    logger.info("Date validation completed.")

    return df


# =====================================================
# TEMPERATURE OUTLIERS
# =====================================================

def handle_temperature_outliers(df, logger):

    outlier_mask = df["temp"] == 0

    outlier_count = outlier_mask.sum()

    if outlier_count > 0:

        df["year_month"] = (
            df["date_time"]
            .dt.to_period("M")
        )

        for period in df["year_month"].unique():

            median_temp = (
                df.loc[
                    (df["year_month"] == period)
                    & (df["temp"] > 0),
                    "temp"
                ]
                .median()
            )

            df.loc[
                (df["year_month"] == period)
                & (df["temp"] == 0),
                "temp"
            ] = median_temp

        logger.warning(
            f"Temperature outliers imputed. "
            f"Affected rows={outlier_count}"
        )

    df.drop(columns=["year_month"], inplace=True)

    return df


# =====================================================
# RAINFALL OUTLIERS
# =====================================================

def handle_rainfall_outliers(df, logger):

    outlier_mask = df["rain_1h"] > 9000

    outlier_count = outlier_mask.sum()

    if outlier_count > 0:

        df["year_month"] = (
            df["date_time"]
            .dt.to_period("M")
        )

        for period in df["year_month"].unique():

            median_rain = (
                df.loc[
                    (df["year_month"] == period)
                    & (df["rain_1h"] <= 9000),
                    "rain_1h"
                ]
                .median()
            )

            df.loc[
                (df["year_month"] == period)
                & (df["rain_1h"] > 9000),
                "rain_1h"
            ] = median_rain

        logger.warning(
            f"Rainfall outliers imputed. "
            f"Affected rows={outlier_count}"
        )

    df.drop(columns=["year_month"], inplace=True)

    return df


# =====================================================
# SAVE FILE
# =====================================================

def save_cleaned_data(df, output_file, logger):

    df.to_csv(
        output_file,
        index=False
    )

    logger.info(
        f"Cleaned dataset saved: {output_file}"
    )


# =====================================================
# MAIN
# =====================================================

def main():

    logger = setup_logging()

    try:

        df = load_data(
            INPUT_FILE,
            logger
        )

        validate_schema(df, logger)

        df = clean_holiday(df, logger)

        df = standardize_weather(df, logger)

        df = remove_duplicates(df, logger)

        df = validate_datetime(df, logger)

        df = handle_temperature_outliers(df, logger)

        df = handle_rainfall_outliers(df, logger)

        save_cleaned_data(
            df,
            OUTPUT_FILE,
            logger
        )
        
        logger.info(
            f"Final dataset shape: {df.shape}"
        )
        
        logger.info(
            "Pipeline completed successfully."
        )

    except Exception:

        logger.error(
            "Pipeline execution failed.",
            exc_info=True
        )


if __name__ == "__main__":
    main()