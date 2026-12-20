import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.etl.custom_preprocess import create_custom_features


def train_custom_model(data):

    df = create_custom_features(data)

    feature_columns = [
        "day_of_week",
        "day_of_month",
        "month",
        "lag_7",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_28"
    ]

    df = df.dropna(
        subset=feature_columns + ["sales"]
    )

    if df.empty:
        raise ValueError(
            "Not enough historical data to train the model."
        )

    unique_dates = sorted(df["date"].unique())

    if len(unique_dates) < 2:
        raise ValueError(
            "Not enough dates available for training and validation."
        )

    split_index = int(len(unique_dates) * 0.8)
    split_date = unique_dates[split_index]

    train_data = df[df["date"] < split_date]
    validation_data = df[df["date"] >= split_date]

    if train_data.empty or validation_data.empty:
        raise ValueError(
            "Insufficient data for training and validation."
        )

    X_train = train_data[feature_columns]
    y_train = train_data["sales"]

    X_validation = validation_data[feature_columns]
    y_validation = validation_data["sales"]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    mae = mean_absolute_error(
        y_validation,
        predictions
    )

    rmse = mean_squared_error(
        y_validation,
        predictions
    ) ** 0.5

    metrics = {
        "MAE": mae,
        "RMSE": rmse
    }

    return model, metrics