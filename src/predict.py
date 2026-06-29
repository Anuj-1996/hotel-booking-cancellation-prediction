import os
import joblib
import pandas as pd

project_directory = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

model_path = os.path.join(
    project_directory,
    "models",
    "hotel_booking_model.pkl"
)

model = joblib.load(model_path)


def predict_booking(data: dict):

    df = pd.DataFrame([data])

    # Feature Engineering
    df["total_guests"] = (
        df["adults"]
        + df["children"]
        + df["babies"]
    )

    df["total_nights"] = (
        df["stays_in_weekend_nights"]
        + df["stays_in_week_nights"]
    )

    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0][1]

    return {
        "prediction": "Cancelled" if prediction == 1 else "Not Cancelled",
        "cancellation_probability": f"{probability:.2%}"
    }