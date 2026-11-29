"""
traffic_cli.py

Smart City Traffic Intelligence
Mini Application

Commands:

1. traffic-on-date
2. weekday-vs-weekend
3. recommend-travel-time
4. weather-impact

"""

import pandas as pd
import argparse
from pathlib import Path

# =====================================================
# PATH CONFIGURATION
# =====================================================

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

DATA_FILE = (
    BASE_DIR.parent / "traffic_featured.csv"
)

if not DATA_FILE.exists():
    DATA_FILE = BASE_DIR / "traffic_featured.csv"


# =====================================================
# LOAD DATA
# =====================================================

def load_data():

    df = pd.read_csv(DATA_FILE)

    df["date_time"] = pd.to_datetime(
        df["date_time"]
    )

    return df


# =====================================================
# COMMAND 1
# TRAFFIC ON DATE
# =====================================================

def traffic_on_date(df, selected_date):

    selected_date = pd.to_datetime(
        selected_date
    ).date()

    filtered = df[
        df["date_time"].dt.date == selected_date
    ]

    if filtered.empty:

        print(
            f"\nNo data found for {selected_date}"
        )

        return

    avg_traffic = (
        filtered["traffic_volume"]
        .mean()
    )

    print(
        f"\nTraffic Summary for {selected_date}"
    )

    print("-" * 40)

    print(
        f"Records: {len(filtered)}"
    )

    print(
        f"Average Traffic: {avg_traffic:.2f}"
    )


# =====================================================
# COMMAND 2
# WEEKDAY VS WEEKEND
# =====================================================

def weekday_vs_weekend(df):

    summary = (
        df.groupby("is_weekend")
        ["traffic_volume"]
        .mean()
    )

    weekday_avg = summary[0]

    weekend_avg = summary[1]

    print("\nWeekday vs Weekend")

    print("-" * 40)

    print(
        f"Weekday Average Traffic : {weekday_avg:.2f}"
    )

    print(
        f"Weekend Average Traffic : {weekend_avg:.2f}"
    )

    print(
        f"Difference : "
        f"{weekday_avg - weekend_avg:.2f}"
    )


# =====================================================
# COMMAND 3
# RECOMMEND TRAVEL TIME
# =====================================================

def recommend_travel_time(df):

    hourly = (
        df.groupby("hour")
        ["traffic_volume"]
        .mean()
        .reset_index()
    )

    best_hour = (
        hourly.sort_values(
            by="traffic_volume"
        )
        .iloc[0]
    )

    print(
        "\nRecommended Travel Time"
    )

    print("-" * 40)

    print(
        f"Best Hour: "
        f"{int(best_hour['hour']):02d}:00"
    )

    print(
        f"Average Traffic: "
        f"{best_hour['traffic_volume']:.2f}"
    )


# =====================================================
# COMMAND 4
# WEATHER IMPACT
# =====================================================

def weather_impact(df):

    summary = (
        df.groupby("weather_main")
        ["traffic_volume"]
        .mean()
        .sort_values(
            ascending=False
        )
    )

    print(
        "\nAverage Traffic by Weather"
    )

    print("-" * 40)

    print(
        summary.round(2)
    )


# =====================================================
# MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        type=str
    )

    parser.add_argument(
        "value",
        nargs="?",
        default=None
    )

    args = parser.parse_args()

    df = load_data()

    if args.command == "traffic-on-date":

        if args.value is None:

            print(
                "Please provide a date."
            )

            return

        traffic_on_date(
            df,
            args.value
        )

    elif args.command == "weekday-vs-weekend":

        weekday_vs_weekend(df)

    elif args.command == "recommend-travel-time":

        recommend_travel_time(df)

    elif args.command == "weather-impact":

        weather_impact(df)

    else:

        print(
            "\nUnknown command."
        )


if __name__ == "__main__":
    main()