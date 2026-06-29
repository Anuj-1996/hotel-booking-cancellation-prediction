# Hotel Booking Cancellation Prediction

## Overview

This project predicts whether a hotel booking is likely to be cancelled based on the information available at the time of reservation. The objective is to help hotel management improve capacity planning, pricing strategies, and revenue management by identifying high-risk bookings before check-in.

The solution includes:

- Exploratory Data Analysis (EDA)
- Data preprocessing and feature engineering
- Machine Learning model development
- Hyperparameter tuning
- MLflow experiment tracking
- FastAPI deployment for real-time predictions

---

## Project Structure

```
hotel-booking-case-study/
│
├── data/
│   └── hotel_bookings.csv
│
├── models/
│   └── hotel_booking_model.pkl
│
├── notebooks/
│   └── hotel_prediction.ipynb
│
├── src/
│   ├── app.py
│   ├── predict.py
│   ├── schema.py
│   └── train.py
│
├── requirements.txt
└── README.md
```

---

## Technology Stack

- Python
- Pandas
- Scikit-learn
- MLflow
- FastAPI
- Joblib

---

## Machine Learning Pipeline

1. Load dataset
2. Handle missing values
3. Perform feature engineering
4. Encode categorical features
5. Train multiple machine learning models
6. Tune the Random Forest model
7. Track experiments using MLflow
8. Save the best-performing model
9. Deploy the model using FastAPI

---

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd hotel-booking-case-study
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the virtual environment

macOS / Linux

```bash
source .venv/bin/activate
```

Windows

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Train the Model

Run the training pipeline to train the model, perform hyperparameter tuning, and save the best model.

```bash
python src/train.py
```

The trained model will be saved in:

```
models/hotel_booking_model.pkl
```

---

## Run the API

Start the FastAPI server.

```bash
uvicorn src.app:app --reload
```

The API will be available at:

```
http://127.0.0.1:8000
```

Swagger Documentation:

```
http://127.0.0.1:8000/docs
```

---

## API Endpoint

### POST `/predict`

Predict whether a booking will be cancelled.

Example Request

```json
{
  "hotel": "City Hotel",
  "lead_time": 60,
  "arrival_date_year": 2017,
  "arrival_date_month": "July",
  "arrival_date_week_number": 27,
  "arrival_date_day_of_month": 5,
  "stays_in_weekend_nights": 2,
  "stays_in_week_nights": 3,
  "adults": 2,
  "children": 0,
  "babies": 0,
  "meal": "BB",
  "country": "PRT",
  "market_segment": "Online TA",
  "distribution_channel": "TA/TO",
  "is_repeated_guest": 0,
  "previous_cancellations": 0,
  "previous_bookings_not_canceled": 0,
  "reserved_room_type": "A",
  "assigned_room_type": "A",
  "booking_changes": 0,
  "deposit_type": "No Deposit",
  "agent": 9,
  "days_in_waiting_list": 0,
  "customer_type": "Transient",
  "adr": 120.5,
  "required_car_parking_spaces": 0,
  "total_of_special_requests": 1
}
```

Example Response

```json
{
  "prediction": "Not Cancelled",
  "cancellation_probability": "41.67%"
}
```

---

## MLflow

Start the MLflow tracking server.

```bash
mlflow ui
```

Open:

```
http://127.0.0.1:5000
```

MLflow records:

- Hyperparameters
- Evaluation metrics
- Model artifacts
- Best-performing experiment

---

## Model

The final solution uses a tuned **Random Forest Classifier**, selected based on evaluation metrics including:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC

---

## Business Value

This solution enables hotels to:

- Predict booking cancellations before check-in
- Improve occupancy planning
- Optimize room pricing
- Reduce revenue loss
- Support operational decision-making through real-time predictions