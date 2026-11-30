from fastapi import FastAPI
import pandas as pd
import joblib
from pathlib import Path

app = FastAPI(
    title="Smart City Traffic Prediction API"
)

BASE_DIR = Path.cwd()

MODEL_DIR = BASE_DIR / "models"

clf = joblib.load(
    MODEL_DIR / "random_forest_classifier.pkl"
)

reg = joblib.load(
    MODEL_DIR / "random_forest_regressor.pkl"
)

DATA_FILE = BASE_DIR / "traffic_featured.csv"

# Build feature template
df = pd.read_csv(DATA_FILE)

drop_cols = [

    "high_risk",
    "traffic_volume",
    "traffic_volume_scaled",
    "traffic_category",
    "date_time",
    "holiday",
    "weather_main",
    "weather_description"

]

X = df.drop(columns=drop_cols)

@app.get("/")
def home():

    return {
        "message":
            "Traffic Prediction API Running"
    }


@app.get("/predict")

def predict():

    sample = X.iloc[[100]]

    risk = int(
        clf.predict(sample)[0]
    )

    volume = float(
        reg.predict(sample)[0]
    )

    if risk == 1:

        recommendation = (
            "High congestion risk."
        )

    elif volume > 4000:

        recommendation = (
            "Moderate traffic expected."
        )

    else:

        recommendation = (
            "Good travel window."
        )

    return {

        "predicted_volume":
            round(volume),

        "high_risk":
            risk,

        "recommendation":
            recommendation

    }