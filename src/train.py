
import os
import joblib
import warnings
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

project_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_path = os.path.join(project_directory, "data", "hotel_bookings.csv")

df = pd.read_csv(dataset_path)

# Remove leakage and high-missing columns
df = df.drop(columns=["reservation_status","reservation_status_date","company"])

# Missing values
df["agent"] = df["agent"].fillna(0)
df["country"] = df["country"].fillna(df["country"].mode()[0])
df["children"] = df["children"].fillna(df["children"].median())

# Feature engineering
df["total_guests"] = df["adults"] + df["children"] + df["babies"]
df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]

X = df.drop(columns="is_canceled")
y = df["is_canceled"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

categorical_features = X.select_dtypes(include="object").columns
numerical_features = X.select_dtypes(exclude="object").columns

preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ("numerical", StandardScaler(), numerical_features)
])

mlflow.set_experiment("Hotel Booking Cancellation")

grid = {
    "n_estimators":[100,200,300],
    "max_depth":[10,20,None],
    "min_samples_split":[2,5],
    "min_samples_leaf":[1,2]
}

best_model=None
best_params=None
best_f1=-1

for params in ParameterGrid(grid):
    with mlflow.start_run(run_name=f"RF_{params['n_estimators']}_{params['max_depth']}"):
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(random_state=42, **params))
        ])
        pipeline.fit(X_train, y_train)

        pred = pipeline.predict(X_test)
        prob = pipeline.predict_proba(X_test)[:,1]

        metrics = {
            "accuracy": accuracy_score(y_test,pred),
            "precision": precision_score(y_test,pred),
            "recall": recall_score(y_test,pred),
            "f1": f1_score(y_test,pred),
            "roc_auc": roc_auc_score(y_test,prob)
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, name="random_forest_model")

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model = pipeline
            best_params = params

model_dir = os.path.join(project_directory,"models")
os.makedirs(model_dir, exist_ok=True)
model_path = os.path.join(model_dir,"hotel_booking_model.pkl")
joblib.dump(best_model, model_path)

print("Training Complete")
print("Best Parameters:", best_params)
print("Best F1:", round(best_f1,4))
print("Saved:", model_path)

import os
import joblib
import warnings
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

project_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_path = os.path.join(project_directory, "data", "hotel_bookings.csv")

df = pd.read_csv(dataset_path)

# Remove leakage and high-missing columns
df = df.drop(columns=["reservation_status","reservation_status_date","company"])

# Missing values
df["agent"] = df["agent"].fillna(0)
df["country"] = df["country"].fillna(df["country"].mode()[0])
df["children"] = df["children"].fillna(df["children"].median())

# Feature engineering
df["total_guests"] = df["adults"] + df["children"] + df["babies"]
df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]

X = df.drop(columns="is_canceled")
y = df["is_canceled"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

categorical_features = X.select_dtypes(include="object").columns
numerical_features = X.select_dtypes(exclude="object").columns

preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ("numerical", StandardScaler(), numerical_features)
])

mlflow.set_experiment("Hotel Booking Cancellation")

grid = {
    "n_estimators":[100,200,300],
    "max_depth":[10,20,None],
    "min_samples_split":[2,5],
    "min_samples_leaf":[1,2]
}

best_model=None
best_params=None
best_f1=-1

for params in ParameterGrid(grid):
    with mlflow.start_run(run_name=f"RF_{params['n_estimators']}_{params['max_depth']}"):
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(random_state=42, **params))
        ])
        pipeline.fit(X_train, y_train)

        pred = pipeline.predict(X_test)
        prob = pipeline.predict_proba(X_test)[:,1]

        metrics = {
            "accuracy": accuracy_score(y_test,pred),
            "precision": precision_score(y_test,pred),
            "recall": recall_score(y_test,pred),
            "f1": f1_score(y_test,pred),
            "roc_auc": roc_auc_score(y_test,prob)
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, name="random_forest_model")

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model = pipeline
            best_params = params

model_dir = os.path.join(project_directory,"models")
os.makedirs(model_dir, exist_ok=True)
model_path = os.path.join(model_dir,"hotel_booking_model.pkl")
joblib.dump(best_model, model_path)

print("Training Complete")
print("Best Parameters:", best_params)
print("Best F1:", round(best_f1,4))
print("Saved:", model_path)
