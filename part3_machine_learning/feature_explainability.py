import pandas as pd
import joblib

rf_model = joblib.load(
    "models/random_forest_classifier.pkl"
)

importance_df = pd.DataFrame({

    "Feature": X.columns,

    "Importance":
        rf_model.feature_importances_

})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(
    importance_df.head(20)
)

importance_df.to_csv(
    "evaluation/feature_explainability.csv",
    index=False
)