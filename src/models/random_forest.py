
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


FEATURE_COLUMNS = [
    "day_of_week",
    "is_weekend",
    "month",
    "day_of_month",
    "lag_7",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
]


def train_random_forest(X_train, y_train):
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def forecast_28_days(model, train_history, validation_data):
    """Generate recursive forecasts without using validation actuals."""

    predictions = []

    for item_id, group in validation_data.groupby("item_id"):
        history = (
            train_history[train_history["item_id"] == item_id]
            .sort_values("date")["sales"]
            .astype(float)
            .tolist()
        )

        for _, row in group.sort_values("date").iterrows():
            date = row["date"]

            features = pd.DataFrame([{
                "day_of_week": date.dayofweek,
                "is_weekend": int(date.dayofweek >= 5),
                "month": date.month,
                "day_of_month": date.day,
                "lag_7": history[-7],
                "lag_28": history[-28],
                "rolling_mean_7": sum(history[-7:]) / 7,
                "rolling_mean_28": sum(history[-28:]) / 28
            }], columns=FEATURE_COLUMNS)

            prediction = max(0, float(model.predict(features)[0]))

            predictions.append({
                "item_id": item_id,
                "date": date,
                "prediction": prediction,
                "actual": row["sales"]
            })

            history.append(prediction)

    return pd.DataFrame(predictions)


def evaluate_model(results):
    mae = mean_absolute_error(
        results["actual"], results["prediction"]
    )
    rmse = mean_squared_error(
        results["actual"], results["prediction"]
    ) ** 0.5

    print("\n--- RANDOM FOREST RESULTS ---")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    return mae, rmse
