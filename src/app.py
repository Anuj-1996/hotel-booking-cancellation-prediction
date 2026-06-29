from fastapi import FastAPI

from src.predict import predict_booking
from src.schema import BookingRequest

app = FastAPI(
    title="Hotel Booking Cancellation API"
)


@app.get("/")
def home():
    return {"message": "Hotel Booking Cancellation Prediction API"}


@app.post("/predict")
def predict(data: BookingRequest):
    return predict_booking(data.model_dump())